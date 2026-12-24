"""Fused 4-stage Triton inference pipeline for LearnedOptimizer(width=96, depth=1).

Pipeline per solver iteration (batch size 1):
1. fused_reduce: mask pinned gradients and compute partial peak/square statistics for free-vertex RMS.
2. fused_encode: build normalized 9-channel node features, run input_encoder (9->96->96) + norm1.
3. fused_update: gather neighbor mean, run graph block (projection + norm2 + 96->384->96 GELU MLP)
                 + output_norm, accumulate fixed-point mean pool, and compute direction head.
4. fused_finish: run scale_head on pooled features, update log_scale, and scale direction -> update.
"""
from concurrent.futures import ThreadPoolExecutor

import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice

from ..state import History
from . import network as learned

WIDTH = 96
TINY = tl.constexpr(1.1754943508222875e-38)
INV_SQRT2 = tl.constexpr(0.7071067811865476)
POOL_SCALE = tl.constexpr(4294967296.0)  # 2**32 fixed-point for deterministic atomic_add
MOVE_SCALE = tl.constexpr(1099511627776.0)  # 2**40, for the sums that `_tied` needs
SQUARES = tl.constexpr(96)  # their places in POOL, behind the pooled features: squares by axis
FOURTHS = tl.constexpr(100)  # and fourth powers, 4 further as in `fused_update`
MIN_LOG_SCALE = tl.constexpr(-20.0)
SHRINK = tl.constexpr(-1.3862943611198906)  # log(0.25), as in solver/guard.py
LEAST = tl.constexpr(2)  # iterations in a time step, however little there is to do


@triton.jit
def _weights(W, k0, n0, OUT: tl.constexpr, K: tl.constexpr, N: tl.constexpr):
    k = k0 + tl.arange(0, K)
    n = n0 + tl.arange(0, N)
    return tl.load(W + k[:, None] * OUT + n[None, :])


@triton.jit
def _linear(xa, xb, W, B, n0, OUT: tl.constexpr, N: tl.constexpr):
    acc = tl.dot(xa, _weights(W, 0, n0, OUT, 64, N), out_dtype=tl.float32)
    acc = tl.dot(xb, _weights(W, 64, n0, OUT, 32, N), acc, out_dtype=tl.float32)
    return acc + tl.load(B + n0 + tl.arange(0, N))[None, :]


@triton.jit
def _normalize(a, b, EPS: tl.constexpr):
    mean = (tl.sum(a, 1) + tl.sum(b, 1)) * (1.0 / 96.0)
    a = a - mean[:, None]
    b = b - mean[:, None]
    variance = (tl.sum(a * a, 1) + tl.sum(b * b, 1)) * (1.0 / 96.0)
    scale = 1.0 / tl.sqrt(variance + EPS)
    return a * scale[:, None], b * scale[:, None]


@triton.jit
def _silu(x):
    return x * tl.sigmoid(x)


@triton.jit
def _gelu(x):
    return 0.5 * x * (1.0 + libdevice.erf(x * INV_SQRT2))


# Triton compiles a kernel anew for every value of a constexpr, and for whole numbers that 16 divides or not,
# which takes seconds each time. So nothing that counts vertices may be either: a scene would wait for it
# at its first run, and at every new size of its mesh.
@triton.jit(do_not_specialize=("N",))
def fused_reduce(G, PIN, LIGHT, RAW, STAT, POOL, N, PARTS: tl.constexpr, ROWS: tl.constexpr, WATCH: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, 4)
    valid = rows < N
    mask = valid[:, None] & (col < 3)[None, :]
    at = rows[:, None] * 3 + col[None, :]
    free = valid & (tl.load(PIN + rows, valid, 1) == 0)
    raw = tl.where(free[:, None], tl.load(G + at, mask, 0.0), 0.0)
    tl.store(RAW + at, raw, mask)
    peak = tl.max(tl.max(tl.abs(raw), 1), 0)
    scaled = raw / tl.where(peak > 0, peak, 1.0)
    if pid < PARTS:  # behind them there is only spare room
        tl.store(STAT + pid, peak)
        tl.store(STAT + PARTS + pid, tl.sum(tl.sum(scaled * scaled, 1), 0))
        tl.store(STAT + 2 * PARTS + pid, tl.sum(free.to(tl.float32), 0))
        if WATCH:  # the largest force on a point in its weights, squared (solver/guard.py)
            weights = raw * tl.load(LIGHT + rows, valid, 0.0)[:, None]
            tl.store(STAT + 3 * PARTS + pid, tl.max(tl.sum(weights * weights, 1), 0))
    if pid == 0:
        tl.store(POOL + tl.arange(0, 128), tl.zeros((128,), tl.int64))


@triton.jit(do_not_specialize=("N", "NPARTS"))
def fused_encode(RAW, LG, LU, LS, PIN, STAT, W1, B1, W2, B2, GAMMA, BETA, H0, V, BLOCK_DEGREE, N, NPARTS,
                 PARTS: tl.constexpr, BM: tl.constexpr, EPS: tl.constexpr):
    if tl.load(BLOCK_DEGREE + tl.program_id(0)) == 0:  # nothing but spare room (solver/room.py)
        return
    part = tl.arange(0, PARTS)
    peaks = tl.load(STAT + part, part < NPARTS, 0.0)
    squares = tl.load(STAT + PARTS + part, part < NPARTS, 0.0)
    free = tl.load(STAT + 2 * PARTS + part, part < NPARTS, 0.0)
    peak = tl.max(peaks, 0)
    ratio = peaks / tl.where(peak > 0, peak, 1.0)
    mean_square = tl.sum(squares * ratio * ratio, 0) / tl.maximum(3.0 * tl.sum(free, 0), 1.0)
    rms = tl.maximum(peak * tl.sqrt(tl.maximum(mean_square, TINY)), TINY)

    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.arange(0, 16)
    valid = (rows < N)[:, None]
    at = rows[:, None] * 3 + col[None, :]
    is_update = (col >= 6) & (col < 9)
    x = tl.load(RAW + at, valid & (col < 3)[None, :], 0.0)
    x += tl.load(LG + at - 3, valid & ((col >= 3) & (col < 6))[None, :], 0.0)
    x += tl.load(LU + at - 6, valid & is_update[None, :], 0.0)
    pinned = tl.load(PIN + rows, rows < N, 1) != 0
    x = tl.where(pinned[:, None] & (col >= 3)[None, :], 0.0, x)
    step = tl.maximum(tl.exp(tl.load(LS + col - 6, is_update, 0.0)), TINY)
    x = x / tl.where(col < 6, rms, step)[None, :]
    dtype = W1.dtype.element_ty
    f = (10.0 * libdevice.tanh(x * 0.1)).to(dtype)

    w = _weights(W1, 0, 0, 96, 16, 64)
    xa = _silu(tl.dot(f, w, out_dtype=tl.float32) + tl.load(B1 + tl.arange(0, 64))[None, :]).to(dtype)
    w = _weights(W1, 0, 64, 96, 16, 32)
    xb = _silu(tl.dot(f, w, out_dtype=tl.float32) + tl.load(B1 + 64 + tl.arange(0, 32))[None, :]).to(dtype)
    ha = _linear(xa, xb, W2, B2, 0, 96, 64)
    hb = _linear(xa, xb, W2, B2, 64, 96, 32)
    ca = tl.arange(0, 64)
    cb = 64 + tl.arange(0, 32)
    tl.store(H0 + rows[:, None] * 96 + ca[None, :], ha.to(H0.dtype.element_ty))
    tl.store(H0 + rows[:, None] * 96 + cb[None, :], hb.to(H0.dtype.element_ty))
    ha, hb = _normalize(ha, hb, EPS)
    ha = ha * tl.load(GAMMA + ca)[None, :] + tl.load(BETA + ca)[None, :]
    hb = hb * tl.load(GAMMA + cb)[None, :] + tl.load(BETA + cb)[None, :]
    tl.store(V + rows[:, None] * 96 + ca[None, :], ha.to(V.dtype.element_ty))
    tl.store(V + rows[:, None] * 96 + cb[None, :], hb.to(V.dtype.element_ty))


@triton.jit(do_not_specialize=("N", "PADDED"))
def fused_update(V, NEIGHBORS, BLOCK_DEGREE, INV_DEGREE, H0, P, BP, W3, B3, W4, B4, D1, BD1, D2, BD2, POOL, DIRECTION, PIN, N,
                 PADDED, BM: tl.constexpr, EPS: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    ca = tl.arange(0, 64)
    cb = 64 + tl.arange(0, 32)
    dtype = W3.dtype.element_ty
    deg_limit = tl.load(BLOCK_DEGREE + pid)
    if deg_limit == 0:
        return

    ma = tl.zeros((BM, 64), tl.float32)
    mb = tl.zeros((BM, 32), tl.float32)
    for slot in range(deg_limit):
        source = tl.load(NEIGHBORS + slot * PADDED + rows)
        ma += tl.load(V + source[:, None] * 96 + ca[None, :]).to(tl.float32)
        mb += tl.load(V + source[:, None] * 96 + cb[None, :]).to(tl.float32)
    inverse = tl.load(INV_DEGREE + rows)[:, None]
    ma *= inverse
    mb *= inverse
    ra = tl.load(H0 + rows[:, None] * 96 + ca[None, :]).to(tl.float32)
    rb = tl.load(H0 + rows[:, None] * 96 + cb[None, :]).to(tl.float32)
    pa = ma.to(dtype)
    pb = mb.to(dtype)
    ra += _linear(pa, pb, P, BP, 0, 96, 64)
    rb += _linear(pa, pb, P, BP, 64, 96, 32)
    xa, xb = _normalize(ra, rb, EPS)
    xa = xa.to(dtype)
    xb = xb.to(dtype)

    ha = tl.zeros((BM, 64), tl.float32)
    hb = tl.zeros((BM, 32), tl.float32)
    for chunk in range(6):
        t = _gelu(_linear(xa, xb, W3, B3, chunk * 64, 384, 64)).to(dtype)
        ha = tl.dot(t, _weights(W4, chunk * 64, 0, 96, 64, 64), ha, out_dtype=tl.float32)
        hb = tl.dot(t, _weights(W4, chunk * 64, 64, 96, 64, 32), hb, out_dtype=tl.float32)
    ha += tl.load(B4 + ca)[None, :] + ra
    hb += tl.load(B4 + cb)[None, :] + rb

    ha, hb = _normalize(ha, hb, EPS)
    # Pool free vertices only, matching LearnedOptimizer.forward.
    keep = ((rows < N) & (tl.load(PIN + rows, rows < N, 1) == 0))[:, None]
    tl.atomic_add(POOL + ca, (tl.sum(tl.where(keep, ha, 0.0), 0) * POOL_SCALE).to(tl.int64))
    tl.atomic_add(POOL + cb, (tl.sum(tl.where(keep, hb, 0.0), 0) * POOL_SCALE).to(tl.int64))
    xa = ha.to(dtype)
    xb = hb.to(dtype)
    ua = _silu(_linear(xa, xb, D1, BD1, 0, 96, 64)).to(dtype)
    ub = _silu(_linear(xa, xb, D1, BD1, 64, 96, 32)).to(dtype)
    direction = libdevice.tanh(_linear(ua, ub, D2, BD2, 0, 16, 16))
    dcol = tl.arange(0, 16)
    tl.store(DIRECTION + rows[:, None] * 4 + dcol[None, :], direction, mask=(dcol < 4)[None, :])
    # Columns 4 to 6 repeat the move, so that one addition serves the squares and the fourth powers.
    moved = tl.where(keep, direction * direction, 0.0)
    moved = tl.where((dcol < 4)[None, :], moved, moved * moved)
    tl.atomic_add(POOL + SQUARES + dcol, (tl.sum(moved, 0) * MOVE_SCALE).to(tl.int64), mask=(dcol < 7) & (dcol != 3))


@triton.jit
def _tied(log_scale, squares, fourths, LEAST_MOVE, most_cut):
    """`network.tied_scale`, from the sums that `fused_update` left in POOL. Moves below 6e-4 may round
    to nothing in the fourth powers. most_cut makes that harmless: so small, they reach it anyway."""
    size = tl.sqrt(fourths / tl.maximum(squares, 1.0))
    cut = tl.maximum(tl.log(tl.maximum(size / LEAST_MOVE, 1e-30)), -most_cut)
    return log_scale + tl.where(squares > 0, tl.minimum(cut, 0.0), 0.0)


@triton.jit
def _watch(size, worst, before, wanted, SIZES, BEST_SCALE, ORDERS, COUNTS, CLOCK, LIMIT, TOLERANCE):
    """solver/guard.py's `_judge`, in the kernel that has the force and the step size at hand: a
    launch of its own cost 3 to 5% of a time step. Returns the step size to go on with."""
    done = tl.load(CLOCK)
    first, best, floor = tl.load(SIZES), tl.load(SIZES + 1), tl.load(SIZES + 2)
    start = (done == 0) | (best < 0.0)
    last = done + 1 >= tl.load(CLOCK + 2)
    # Written so that a force that is not a number goes back too.
    fine = start | (size <= tl.where(last, 0.5 * LIMIT, LIMIT) * best) | (size <= tl.maximum(first, floor))
    keep = start | (fine & (size < best))
    col = tl.arange(0, 4)
    scale = tl.load(BEST_SCALE + col, col < 3, 0.0)
    scale = tl.where(keep, before, tl.where(fine, scale, scale + SHRINK))
    acted = tl.where(start, 0, tl.load(ORDERS + 2))
    back = 1 - fine.to(tl.int32)
    tl.store(BEST_SCALE + col, scale, col < 3)
    tl.store(SIZES, tl.where(start, size, first))
    tl.store(SIZES + 1, tl.where(keep, size, best))
    tl.store(COUNTS, tl.load(COUNTS) + back * (1 - acted))
    tl.store(COUNTS + 1, tl.load(COUNTS + 1) + back * last.to(tl.int32))
    tl.store(ORDERS, keep.to(tl.int32))
    tl.store(ORDERS + 1, back)
    tl.store(ORDERS + 2, tl.maximum(acted, back))
    solved = fine & (worst < TOLERANCE * TOLERANCE) & (done + 1 >= LEAST)
    tl.store(ORDERS + 3, solved.to(tl.int32))
    tl.store(COUNTS + 2, tl.load(COUNTS + 2) + 1)
    return tl.where(fine, wanted, scale)


@triton.jit(do_not_specialize=("N", "NPARTS"))
def fused_finish(POOL, DIRECTION, LS, S1, BS1, S2, BS2, UPDATE, LS_NEW, STAT, LEAST_MOVE, MOST_CUT, N, NPARTS,
                 SIZES, BEST_SCALE, ORDERS, COUNTS, CLOCK, LIMIT, TOLERANCE,
                 PARTS: tl.constexpr, ROWS: tl.constexpr, WATCH: tl.constexpr):
    part = tl.arange(0, PARTS)
    free = tl.maximum(tl.sum(tl.load(STAT + 2 * PARTS + part, part < NPARTS, 0.0), 0), 1.0)
    k = tl.arange(0, 128)
    sums = tl.load(POOL + k).to(tl.float32)
    pooled = sums * (1.0 / POOL_SCALE) / free
    y = _silu(tl.sum(pooled[:, None] * tl.load(S1 + k[:, None] * 128 + k[None, :]), 0) + tl.load(BS1 + k))
    col = tl.arange(0, 4)
    z = tl.sum(y[:, None] * tl.load(S2 + k[:, None] * 4 + col[None, :]), 0) + tl.load(BS2 + col)
    before = tl.load(LS + col, col < 3, 0.0)
    log_scale = tl.maximum(before + (2.0 * libdevice.tanh(z * 0.5) - 1.0), MIN_LOG_SCALE)
    pid = tl.program_id(0)
    if pid == 0:
        at = k[:, None] - col[None, :]
        squares = tl.sum(tl.where(at == SQUARES, sums[:, None], 0.0), 0)
        fourths = tl.sum(tl.where(at == FOURTHS, sums[:, None], 0.0), 0)
        opened = tl.maximum(_tied(log_scale, squares, fourths, LEAST_MOVE, tl.load(MOST_CUT)), MIN_LOG_SCALE)
        if WATCH:
            peaks = tl.load(STAT + part, part < NPARTS, 0.0)
            shares = tl.load(STAT + PARTS + part, part < NPARTS, 0.0)
            size = tl.sqrt(tl.sum(shares * peaks * peaks, 0) / free)
            worst = tl.max(tl.load(STAT + 3 * PARTS + part, part < NPARTS, 0.0), 0)
            opened = _watch(size, worst, before, opened,
                            SIZES, BEST_SCALE, ORDERS, COUNTS, CLOCK, LIMIT, TOLERANCE)
        tl.store(LS_NEW + col, opened, col < 3)
    rows = pid * ROWS + tl.arange(0, ROWS)
    mask = (rows < N)[:, None] & (col < 3)[None, :]
    direction = tl.load(DIRECTION + rows[:, None] * 4 + col[None, :], mask, 0.0)
    tl.store(UPDATE + rows[:, None] * 3 + col[None, :], tl.exp(log_scale)[None, :] * direction, mask)


def _pack_weight(linear, device, *, columns=None, rows=None, scale=None, out_dtype=torch.float16):
    w = linear.weight.detach().double().T
    if scale is not None:
        w = scale.detach().double()[:, None] * w
    out = torch.zeros(rows or w.shape[0], columns or w.shape[1], dtype=torch.float64, device=device)
    out[:w.shape[0], :w.shape[1]] = w
    return out.to(out_dtype).contiguous()


def _pack_bias(linear, device, *, size=None, norm=None):
    b = linear.bias.detach().double()
    if norm is not None:
        b = b + norm.bias.detach().double() @ linear.weight.detach().double().T
    out = torch.zeros(size or len(b), dtype=torch.float64, device=device)
    out[:len(b)] = b
    return out.float()


def division(vertices):
    """How the vertices are divided among the GPU's threads: how many go to a block of the network and its
    warps, how many to a part of the sums over all, and of how many parts those are added. The last digit of
    a sum of floats depends on it."""
    block, warps = (32, 2) if vertices < 12000 else (64, 4)
    rows = max(64, triton.next_power_of_2(triton.cdiv(vertices, 256)))
    return block, warps, rows, triton.next_power_of_2(triton.cdiv(vertices, rows))


def most_vertices(divided):
    """How many vertices the division for this many can hold."""
    _, _, rows, parts = division(divided)
    return rows * parts


def _compile(kernels):
    """Compile those that are not in Triton's cache yet, side by side: a scene that is run for the first time on
    a machine waits for them. Without this each would be compiled when it is launched, one after the other."""
    try:
        from triton.runtime._async_compile import AsyncCompileMode
    except ImportError:  # not a public part of Triton
        return
    with ThreadPoolExecutor(len(kernels)) as pool, AsyncCompileMode(pool):
        for kernel, grid, options, inputs in kernels:
            kernel.warmup(*inputs, grid=grid, **options)


class FusedOptimizer:
    """Fused FP16 Triton inference kernel for LearnedOptimizer(width=96, depth=1)."""

    @staticmethod
    def supports(network) -> bool:
        return network.width == WIDTH and network.depth == 1

    def __init__(self, network, graph, vertices, degree=None, like=None, divided=None):
        """degree: neighbours of a vertex to have room for, with graph None. load() then gives the mesh.
        divided: the number of vertices to choose the division among the GPU's threads by, if not all: those
        without the spare ones. like: another one, whose division to take over. Two with the same division and
        the same vertices give the same results to the bit, whatever room they have."""
        device = network.input_encoder[0].weight.device
        if not self.supports(network):
            raise ValueError("fused inference requires width=96 and depth=1")
        block, warps, rows, parts = (division(divided or vertices) if like is None else
                                     (like.block, like.warps, like.stat_rows, like.parts_padded))
        self.compiled = False
        self.vertices = vertices
        self.block = block
        self.warps = warps
        padded = triton.cdiv(vertices, block) * block

        encoder = network.input_encoder
        block0 = network.blocks[0]
        mlp = block0.mlp
        direction = network.direction_head
        scale = network.scale_head
        norm1 = block0.norm1
        norm2 = block0.norm2
        out_norm = network.output_norm

        self.eps = norm1.eps
        self.w1 = _pack_weight(encoder[0], device, rows=16)
        self.b1 = _pack_bias(encoder[0], device)
        self.w2 = _pack_weight(encoder[2], device)
        self.b2 = _pack_bias(encoder[2], device)
        self.gamma = norm1.weight.detach().float().clone()
        self.beta = norm1.bias.detach().float().clone()
        self.p = _pack_weight(block0.projection, device)
        self.bp = _pack_bias(block0.projection, device)
        self.w3 = _pack_weight(mlp[0], device, scale=norm2.weight)
        self.b3 = _pack_bias(mlp[0], device, norm=norm2)
        self.w4 = _pack_weight(mlp[2], device)
        self.b4 = _pack_bias(mlp[2], device)
        self.d1 = _pack_weight(direction[0], device, scale=out_norm.weight)
        self.bd1 = _pack_bias(direction[0], device, norm=out_norm)
        self.d2 = _pack_weight(direction[2], device, columns=16)
        self.bd2 = _pack_bias(direction[2], device, size=16)
        self.d2[:, 4:7], self.bd2[4:7] = self.d2[:, :3].clone(), self.bd2[:3].clone()  # for the sums in `fused_update`
        self.s1 = _pack_weight(scale[0], device, columns=128, rows=128, scale=out_norm.weight, out_dtype=torch.float32)
        self.bs1 = _pack_bias(scale[0], device, size=128, norm=out_norm)
        self.s2 = _pack_weight(scale[2], device, columns=4, rows=128, out_dtype=torch.float32)
        self.bs2 = _pack_bias(scale[2], device, size=4)

        self.padded = padded
        # Coalesced SoA neighbor table (degree, padded) + per-block max degree to skip padded slots. Blocks
        # of vertices without any neighbour, not even themselves, are left out altogether.
        if graph is not None:
            degree = max(int((graph.row_ptr[1:] - graph.row_ptr[:-1]).max()), 1)
        self.neighbors = torch.empty((degree, padded), dtype=torch.int32, device=device)
        self.block_degree = torch.empty(padded // block, dtype=torch.int32, device=device)
        self.inverse_degree = torch.ones(padded, device=device)
        self.stat_rows, self.parts_padded = rows, parts
        self.launched = triton.cdiv(vertices, rows)
        self.parts = min(self.launched, parts)
        self.stat = torch.zeros(4 * self.parts_padded, device=device)
        self.h0 = torch.zeros(padded, WIDTH, dtype=torch.float16, device=device)
        # Extra zero row at index `padded` acts as a sentinel for padded neighbor slots.
        self.v = torch.zeros(padded + 1, WIDTH, dtype=torch.float16, device=device)
        self.pool = torch.zeros(128, dtype=torch.int64, device=device)
        self.direction = torch.zeros(padded, 4, device=device)
        self.most_cut = torch.full((1,), learned.MOST_CUT, device=device)
        if graph is not None:
            self._fill(graph)

    def _fill(self, graph):
        vertices, device = self.vertices, self.neighbors.device
        counts = graph.row_ptr[1:] - graph.row_ptr[:-1]
        rows = torch.repeat_interleave(torch.arange(vertices, device=device), counts)
        slots = torch.arange(len(rows), device=device) - graph.row_ptr[rows]
        self.neighbors.fill_(self.padded)
        self.neighbors[slots, rows] = graph.neighbors.to(torch.int32)
        self._count(counts)

    def _count(self, counts):
        padded_counts = torch.zeros(self.padded, dtype=torch.int32, device=counts.device)
        padded_counts[:self.vertices] = counts.to(torch.int32)
        self.block_degree.copy_(padded_counts.view(-1, self.block).amax(dim=1))
        self.direction.zero_()  # stays so in blocks that are left out
        self.inverse_degree[:self.vertices] = 1 / counts.clamp_min(1)

    @torch.no_grad()
    def load(self, sources, targets, used=None):
        """Take another mesh of as many vertices, by the pairs of vertices it joins, in any order and as often
        as they come. Captured CUDA graphs follow. The same table as from the MeshGraph of those pairs, made
        without a list whose length the host would have to wait for. Returns the most neighbours a vertex
        has, as a tensor: if that is more than len(self.neighbors), they did not fit.

        used: how many vertices are not spare room. Those behind them count as having no neighbours, so that
        their blocks are left out, that of the idle vertex too, which spare cells and edges name."""
        n, (depth, width) = self.vertices, self.neighbors.shape
        # By vertex, then neighbour, itself last.
        key = (targets * (n + 1) + torch.where(sources == targets, n, sources)).sort().values
        first = torch.ones_like(key, dtype=torch.bool)
        first[1:] = key[1:] != key[:-1]
        targets, sources = key // (n + 1), key % (n + 1)
        sources = torch.where(sources == n, targets, sources)
        counts = key.new_zeros(n).index_add_(0, targets, first.long())
        if used is not None:
            counts[used:].zero_()
        slots = first.cumsum(0) - 1 - (counts.cumsum(0) - counts)[targets]
        # Repeated pairs go to one entry past the table's end.
        table = self.neighbors.new_full((depth * width + 1,), width)
        table[torch.where(first, slots.clamp_max(depth - 1) * width + targets, depth * width)] = sources.to(torch.int32)
        self.neighbors.copy_(table[:-1].view(depth, width))
        self._count(counts)
        return counts.max()

    def __call__(self, *, gradient, history, pinned, graph, most_cut=None, guard=None, clock=None):
        """most_cut: one number on the GPU, as in `network.tied_scale`. Captured CUDA graphs follow it. guard, clock: judge the step on the way (solver/guard.py); then the solver need not."""
        if gradient.shape[0] != 1:
            raise ValueError(f"fused inference requires batch size 1, got {gradient.shape[0]}")
        n = self.vertices
        raw = torch.empty_like(gradient)
        update = torch.empty_like(gradient)
        log_scale = torch.empty_like(history.log_scale)
        pinned_u8 = pinned.view(torch.uint8)
        blocks = (triton.cdiv(n, self.block),)
        kernels = (
            (fused_reduce, (self.launched,), dict(num_warps=4), (
                gradient, pinned_u8, self.stat if guard is None else guard.light, raw, self.stat, self.pool, n,
                self.parts_padded, self.stat_rows, guard is not None)),
            (fused_encode, blocks, dict(num_warps=self.warps, num_stages=1), (
                raw, history.last_gradient, history.last_update, history.log_scale, pinned_u8, self.stat,
                self.w1, self.b1, self.w2, self.b2, self.gamma, self.beta, self.h0, self.v,
                self.block_degree, n, self.parts, self.parts_padded, self.block, self.eps)),
            (fused_update, blocks, dict(num_warps=self.warps, num_stages=1), (
                self.v, self.neighbors, self.block_degree, self.inverse_degree, self.h0, self.p, self.bp,
                self.w3, self.b3, self.w4, self.b4, self.d1, self.bd1, self.d2, self.bd2, self.pool, self.direction,
                pinned_u8, n, self.padded, self.block, self.eps)),
            (fused_finish, (triton.cdiv(n, 512),), dict(num_warps=4), (
                self.pool, self.direction, history.log_scale, self.s1, self.bs1, self.s2, self.bs2,
                update, log_scale, self.stat, learned.LEAST_MOVE,
                self.most_cut if most_cut is None else most_cut, n, self.parts,
                *(guard.buffers(clock) if guard is not None else (*[self.stat] * 5, 0.0, 0.0)),
                self.parts_padded, 512, guard is not None)),
        )
        if not self.compiled:
            _compile(kernels)
            self.compiled = True
        for kernel, grid, options, inputs in kernels:
            kernel[grid](*inputs, **options)
        return update, History(raw, update, log_scale)
