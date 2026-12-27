"""A straight step at the start of each time step: all points at once, as if every force went on growing evenly.

The learned network moves what is near quickly, and what is far apart slowly: in a few iterations a hanging cloth passes on
its weight over a few cells, and it falls as if through syrup. So a time step now begins with one linear system for the
whole scene, (M / dt^2 + H) move = -gradient, and the network does the rest, which is what does not grow evenly.

H holds how the forces answer to a move: of cloth, hinges, cells, tissue, enclosed volume, rubber and joints, and of all
contacts and their friction. Ways of giving in more and more (a buckling sheet, a cell turning over) count as free,
so H has no slope that leads uphill. Liquids are not in it, and the points of rigid bodies stay where they are.

An energy term around the solver's own says by its class attribute `in_matrix` what it is: "tissue"
(engine/physics/tissue_energy.py), "rubber", "firm", "threads", "fibre", "ties", "lips", "stitches" or "lines". Of each kind there may be any number.
A term without the attribute is not in H. If it is stiff, most solves are turned down.

It is solved with SWEEPS Chebyshev iterations, each of which passes on forces by one cell. They need a bound on the
largest eigenvalue of D^-1 (M / dt^2 + H), with D a 3 x 3 block for each point. For any part whose matrix has no negative
eigenvalue and that holds n points, the matrix is at most n times its own diagonal blocks. So D is the sum of those over
all parts, and the bound is 1, for every mesh, shape and stiffness, with nothing to measure or guess.

An enclosed volume ties all points of its surface to each other, by g g^T, with g how the volume grows with each point
times the root of K / V. It is kept as g, and each sweep adds up g . move over the surface for the next one. In D stands
|g| summed over the surface times g g^T / |g|, which is at least as much.

The step is turned down where the energy would rise by it (_weigh), or where there are more contacts than MOST. The time
step then goes on from where it was, as without it, and gets the WITHOUT iterations more that the solve stands for. The
next steps are made without a solve: one, and twice as many each time it is turned down again, up to LONGEST.

With SolverConfig.second_solve some steps get a second solve after 3 iterations: those in which the force left over does much work (look).

Some steps get more iterations than the scene asks for: HARD more in a hard landing (_turn_down), and at least PUSHED in
all while a rigid body is being pushed (_whether).

All sums are of whole numbers, so that runs repeat to the bit (nedo/sums.py).
"""
import math
import torch
import warp as wp

from ..energy.contact import contact_potential
from ..energy.fibre import drawn, pair_ways, taut
from ..energy.firm import far_enough, rise, six_ways, stretched
from ..energy.threads import pull, stiffening
from ..energy.kernels import (FrictionTable, _contact_bucket_limit, _ee_cull_and_closest, _vt_cull_and_closest, face_moduli,
                              pair_friction)
from ..sums import Forces, Sum, add_force, from_units, sum_by
from ..warp_utils import from_torch, warp_stream
from .balance import ROUNDS
from .flight import pieces
from .guard import SECOND
from .rigid import grip, slip_force

wp.set_module_options({"enable_backward": False})
SWEEPS = 36
REACH = 1.5  # over SWEEPS, squared: the smallest eigenvalue that is damped fully. Smoother moves are only begun
MOST = 65536  # contacts
WITHOUT = wp.constant(2)
PUSHED = wp.constant(8)  # iterations at least while a rigid body is pushed, as the matrix does not know how it gives way
EASY = wp.constant(2.0)  # m/s^2: so near to rest, or to a free fall, it counts as not pushed
HARD = wp.constant(4)
SHORT = wp.constant(wp.int64(3))  # the slope at the end of a good move is less than the one at its start by this factor
UNIT = wp.constant(2.0 ** 24)  # per N/m
STIFFEST = wp.constant(1.0e9)  # N/m, for one element. The sums hold 500 of them. Real ones stay a thousand times below
FINE = wp.constant(2.0 ** 40)  # per N
JOULE = wp.constant(2.0 ** 40)
_MUCH = wp.constant(8.0)  # J, for one point. A million of them still fit
_DOWN = wp.constant(3)  # in the guard's counts
_HARD = wp.constant(4)
_SECOND = wp.constant(SECOND)
HEIGHT = 0.002  # m. A second solve where the force left over does more work on an object than lifts it so far
_OUT = wp.constant(5)
_PUSHED = wp.constant(6)
LONGEST = wp.constant(16)  # steps without a solve in a row
PLACES = 64  # contacts of one point that the matrix knows one by one
_PLACES = wp.constant(PLACES)
Sheet = wp.types.matrix(shape=(9, 6), dtype=wp.float32)
Cell = wp.types.matrix(shape=(12, 9), dtype=wp.float32)


@wp.func
def add_block(blocks: wp.array2d[wp.int64], slot: int, k: int, v: float):
    wp.atomic_add(blocks, slot, k, wp.int64(wp.rint(v * UNIT)))


@wp.func
def put(blocks: wp.array2d[wp.int64], slot: int, m: wp.mat33):
    """Into a block above the diagonal. Those below it are not summed, and have no slot (_settle fills them)."""
    if slot >= 0:
        for i in range(3):
            for j in range(3):
                add_block(blocks, slot, 3 * i + j, m[i, j])


@wp.func
def put_upper(blocks: wp.array2d[wp.int64], slot: int, m: wp.mat33):
    for i in range(3):
        for j in range(i, 3):
            add_block(blocks, slot, 3 * i + j, m[i, j])


@wp.func
def root(v: float):
    return wp.sqrt(wp.max(v, 0.0))


@wp.func
def within(size: float):
    """The share of an element, of this size in N/m, that fits into the sums. An element is made weaker only as a
    whole: so it still resists every move, and the bound holds. 0 if it is not a number."""
    if size <= STIFFEST:
        return 1.0
    if wp.isfinite(size):
        return STIFFEST / size
    return 0.0


@wp.func
def resist_matrix(n: wp.vec3, along: float, across: float):
    return across * wp.identity(3, dtype=wp.float32) + (along - across) * wp.outer(n, n)


@wp.func
def sheet(f: int, ids: wp.vec3i, x: wp.array[wp.vec3], d: wp.mat22, A: float, mu: float, bulk: float, limit: float,
          slots: wp.array2d[int], blocks: wp.array2d[wp.int64], extra: wp.array2d[wp.int64]):
    """One triangle, in the six ways in which it can deform. A way in which it would give in more and more
    counts as free. limit above 0: a rubber wall of shear modulus mu that locks there (engine/physics/rubber.py)."""
    a, b = x[ids[1]] - x[ids[0]], x[ids[2]] - x[ids[0]]
    d00, d10, d01, d11 = d[0, 0], d[1, 0], d[0, 1], d[1, 1]
    f0, f1 = a * d00 + b * d10, a * d01 + b * d11
    # singular values: rotate the rest axes so that f0 and f1 are at right angles
    c, s = float(1.0), float(0.0)
    p, q = 2.0 * wp.dot(f0, f1), wp.dot(f0, f0) - wp.dot(f1, f1)
    if p * p + q * q > 1.0e-20:
        angle = 0.5 * wp.atan2(p, q)
        c, s = wp.cos(angle), wp.sin(angle)
    g0, g1 = c * f0 + s * f1, c * f1 - s * f0
    s0, s1 = wp.max(wp.length(g0), 1.0e-6), wp.max(wp.length(g1), 1.0e-6)
    u0, u1 = g0 / s0, g1 / s1
    n = wp.cross(u0, u1)
    b0 = wp.vec3(-d00 - d10, d00, d10)
    b1 = wp.vec3(-d01 - d11, d01, d11)
    b0, b1 = c * b0 + s * b1, c * b1 - s * b0
    J = s0 * s1
    if limit > 0.0:
        JJ = 1.0 / (J * J)
        t0, t1 = s0 - JJ / s0, s1 - JJ / s1
        excess = (s0 * s0 + s1 * s1 + JJ - 3.0) / limit
        scale, more = mu / (1.0 - wp.min(excess, 0.95)), float(0.0)
        if excess < 0.95:
            more = 2.0 * scale * scale / (mu * limit)
        k00, k11 = scale * (1.0 + 3.0 * JJ / (s0 * s0)) + more * t0 * t0, scale * (1.0 + 3.0 * JJ / (s1 * s1)) + more * t1 * t1
        k01 = scale * 2.0 * JJ / J + more * t0 * t1
        same, turned = scale * (1.0 + JJ / J), scale * (1.0 - JJ / J)
        out0, out1 = scale * (1.0 - JJ / (s0 * s0)), scale * (1.0 - JJ / (s1 * s1))
    else:
        p1 = bulk * (J - 1.0) - mu
        k00, k11, k01 = mu + bulk * s1 * s1, mu + bulk * s0 * s0, p1 + bulk * J
        same, turned = mu - p1, mu + p1
        out0, out1 = mu + p1 * s1 / s0, mu + p1 * s0 / s1
    half, mean = 0.5 * (k00 - k11), 0.5 * (k00 + k11)
    rad = wp.sqrt(half * half + k01 * k01)
    t = 0.5 * wp.atan2(k01, half)
    ct, st = wp.cos(t), wp.sin(t)
    r = 0.70710678
    W = Sheet()
    e0, e1, e2, e3, e4, e5 = root(A * (mean + rad)), root(A * (mean - rad)), root(A * same), root(A * turned), root(A * out0), root(A * out1)
    for a_ in range(3):
        v0, v1 = b0[a_], b1[a_]
        w0, w1 = e0 * (ct * u0 * v0 + st * u1 * v1), e1 * (ct * u1 * v1 - st * u0 * v0)
        w2, w3 = e2 * r * (u1 * v0 + u0 * v1), e3 * r * (u1 * v0 - u0 * v1)
        w4, w5 = e4 * v0 * n, e5 * v1 * n
        for c_ in range(3):
            W[3 * a_ + c_, 0] = w0[c_]
            W[3 * a_ + c_, 1] = w1[c_]
            W[3 * a_ + c_, 2] = w2[c_]
            W[3 * a_ + c_, 3] = w3[c_]
            W[3 * a_ + c_, 4] = w4[c_]
            W[3 * a_ + c_, 5] = w5[c_]
    part = within(wp.ddot(W, W))
    if part == 0.0:
        return
    for i in range(3):
        for j in range(3):
            slot = slots[f, 3 * i + j]
            if slot >= 0:
                for a_ in range(3):
                    for c_ in range(3):
                        if i != j or a_ <= c_:
                            v = float(0.0)
                            for k in range(6):
                                v += W[3 * i + a_, k] * W[3 * j + c_, k]
                            v *= part
                            add_block(blocks, slot, 3 * a_ + c_, v)
                            if i == j:
                                add_block(extra, ids[i], 3 * a_ + c_, -v)


@wp.kernel(module="unique")
def _faces(x: wp.array[wp.vec3], faces: wp.array2d[wp.int32], dm: wp.array3d[float], area: wp.array[float],
           mu0: float, bulk0: float, slope: float, own: wp.array[wp.vec3], slots: wp.array2d[int], blocks: wp.array2d[wp.int64],
           extra: wp.array2d[wp.int64]):
    f = wp.tid()
    m = face_moduli(own, f, mu0, bulk0, slope)
    if area[f] == 0.0 or (m[0] == 0.0 and m[1] == 0.0):
        return
    sheet(f, wp.vec3i(faces[f, 0], faces[f, 1], faces[f, 2]), x, wp.mat22(dm[f, 0, 0], dm[f, 0, 1], dm[f, 1, 0], dm[f, 1, 1]),
          area[f], m[0], m[1], 0.0, slots, blocks, extra)


@wp.kernel(module="unique")
def _rubber(x: wp.array[wp.vec3], faces: wp.array2d[wp.int64], inverse: wp.array[wp.mat22], weight: wp.array[float], limit: float,
            slots: wp.array2d[int], blocks: wp.array2d[wp.int64], extra: wp.array2d[wp.int64]):
    f = wp.tid()
    if weight[f] == 0.0:
        return
    sheet(f, wp.vec3i(int(faces[f, 0]), int(faces[f, 1]), int(faces[f, 2])), x, inverse[f], 1.0, weight[f], 0.0, limit, slots, blocks, extra)


@wp.func
def put_sheet(f: int, ids: wp.vec3i, W: Sheet, slots: wp.array2d[int], blocks: wp.array2d[wp.int64], extra: wp.array2d[wp.int64]):
    """A triangle's matrix, W W^T: a column for each of the ways in which it can deform. sheet() has these lines of its own: calling
    this there changed the last digits of runs with cloth."""
    part = within(wp.ddot(W, W))
    if part == 0.0:
        return
    for i in range(3):
        for j in range(3):
            slot = slots[f, 3 * i + j]
            if slot >= 0:
                for a_ in range(3):
                    for c_ in range(3):
                        if i != j or a_ <= c_:
                            v = float(0.0)
                            for k in range(6):
                                v += W[3 * i + a_, k] * W[3 * j + c_, k]
                            v *= part
                            add_block(blocks, slot, 3 * a_ + c_, v)
                            if i == j:
                                add_block(extra, ids[i], 3 * a_ + c_, -v)


@wp.kernel(module="unique")
def _firm(x: wp.array[wp.vec3], faces: wp.array[wp.vec3i], inverse: wp.array[wp.mat22], law: wp.array[wp.vec3],
          slots: wp.array2d[int], blocks: wp.array2d[wp.int64], extra: wp.array2d[wp.int64]):
    """What a skin resists beyond its own law where it has turned firm (energy/firm.py)."""
    f = wp.tid()
    ids, d = faces[f], inverse[f]
    a, b = x[ids[1]] - x[ids[0]], x[ids[2]] - x[ids[0]]
    f0, f1 = a * d[0, 0] + b * d[1, 0], a * d[0, 1] + b * d[1, 1]
    if not far_enough(f0, f1, law[f]):
        return
    s = stretched(f0, f1)
    k = six_ways(s.size, law[f])
    n = wp.cross(s.first, s.second)
    b0 = wp.vec3(-d[0, 0] - d[1, 0], d[0, 0], d[1, 0])
    b1 = wp.vec3(-d[0, 1] - d[1, 1], d[0, 1], d[1, 1])
    b0, b1 = s.cos * b0 + s.sin * b1, s.cos * b1 - s.sin * b0
    e0, e1, e2, e3, e4, e5 = wp.sqrt(k[0]), wp.sqrt(k[1]), wp.sqrt(0.5 * k[2]), wp.sqrt(0.5 * k[3]), wp.sqrt(k[4]), wp.sqrt(k[5])
    W = Sheet()
    for i in range(3):
        for c in range(3):
            W[3 * i + c, 0] = e0 * b0[i] * s.first[c]
            W[3 * i + c, 1] = e1 * b1[i] * s.second[c]
            W[3 * i + c, 2] = e2 * (b0[i] * s.second[c] + b1[i] * s.first[c])
            W[3 * i + c, 3] = e3 * (b0[i] * s.second[c] - b1[i] * s.first[c])
            W[3 * i + c, 4] = e4 * b0[i] * n[c]
            W[3 * i + c, 5] = e5 * b1[i] * n[c]
    put_sheet(f, ids, W, slots, blocks, extra)


@wp.kernel(module="unique")
def _threads(x: wp.array[wp.vec3], faces: wp.array[wp.vec3i], inverse: wp.array[wp.mat22], area: wp.array[float],
             law: wp.array[wp.vec3], slots: wp.array2d[int], blocks: wp.array2d[wp.int64], extra: wp.array2d[wp.int64]):
    """What the threads of a face resist (energy/threads.py): a pull along each, and a turn of one that is taut."""
    f = wp.tid()
    if law[f][0] + law[f][1] <= 0.0:
        return
    ids, d = faces[f], inverse[f]
    a, b = x[ids[1]] - x[ids[0]], x[ids[2]] - x[ids[0]]
    W = Sheet()
    for k in range(2):
        now = a * d[0, k] + b * d[1, k]
        s = wp.max(wp.length(now), 1e-6)
        along = now / s
        aside = wp.normalize(wp.cross(along, wp.where(wp.abs(along[0]) < 0.6, wp.vec3(1.0, 0.0, 0.0), wp.vec3(0.0, 1.0, 0.0))))
        third = wp.cross(along, aside)
        whole = area[f] * law[f][k]
        e0, e1 = wp.sqrt(whole * stiffening(s, law[f][2])), wp.sqrt(whole * wp.max(pull(s, law[f][2]), 0.0) / s)
        share = wp.vec3(-d[0, k] - d[1, k], d[0, k], d[1, k])
        for i in range(3):
            for c in range(3):
                W[3 * i + c, 3 * k] = e0 * share[i] * along[c]
                W[3 * i + c, 3 * k + 1] = e1 * share[i] * aside[c]
                W[3 * i + c, 3 * k + 2] = e1 * share[i] * third[c]
    put_sheet(f, ids, W, slots, blocks, extra)


@wp.func
def normal_derivative(normal: wp.vec3, length: float, gradient: wp.vec3):
    return (gradient - normal * wp.dot(normal, gradient)) / length


@wp.kernel(module="unique")
def _hinges(x: wp.array[wp.vec3], hinges: wp.array2d[wp.int32], weight: wp.array[float], slots: wp.array2d[int],
            blocks: wp.array2d[wp.int64], extra: wp.array2d[wp.int64]):
    h = wp.tid()
    if hinges[h, 0] == hinges[h, 1] or weight[h] == 0.0:
        return
    x0, x1, x2, x3 = x[hinges[h, 0]], x[hinges[h, 1]], x[hinges[h, 2]], x[hinges[h, 3]]
    a, b, c, d = x2 - x0, x3 - x0, x3 - x1, x2 - x1
    first, second, edge = wp.cross(a, b), wp.cross(c, d), x3 - x2
    al, bl, el = wp.length(first), wp.length(second), wp.length(edge)
    if al < 1e-6 or bl < 1e-6 or el < 1e-6:
        return
    n1, n2, tangent = first / al, second / bl, edge / el
    cross = wp.cross(n1, n2)
    cosine, sine = wp.dot(n1, n2), wp.dot(tangent, cross)
    scale = 1.0 / (cosine * cosine + sine * sine)
    dc, ds = -sine * scale, cosine * scale
    g1 = normal_derivative(n1, al, dc * n2 + ds * wp.cross(n2, tangent))
    g2 = normal_derivative(n2, bl, dc * n1 + ds * wp.cross(tangent, n1))
    ge = normal_derivative(tangent, el, ds * cross)
    ga, gb, gc, gd = wp.cross(b, g1), wp.cross(g1, a), wp.cross(d, g2), wp.cross(g2, c)
    g = wp.matrix_from_rows(-ga - gb, -gc - gd, ga + gd - ge)
    last = gb + gc + ge
    part = weight[h] * within(weight[h] * (wp.ddot(g, g) + wp.dot(last, last)))
    if part == 0.0:
        return
    for i in range(4):
        u = last
        if i < 3:
            u = g[i]
        for j in range(4):
            v = last
            if j < 3:
                v = g[j]
            put(blocks, slots[h, 4 * i + j], part * wp.outer(u, v))


@wp.kernel(module="unique")
def _ties(points: wp.array2d[int], share: wp.array2d[float], stiffness: wp.array[float], slots: wp.array2d[int],
          blocks: wp.array2d[wp.int64], extra: wp.array2d[wp.int64]):
    """Points whose places, times their shares, are to add up to a fixed one: joints and stitches."""
    t = wp.tid()
    count = share.shape[1]
    whole = float(0.0)
    for i in range(count):
        whole += wp.abs(share[t, i])
    for i in range(count):
        for j in range(count):
            put(blocks, slots[t, count * i + j], stiffness[t] * share[t, i] * share[t, j] * wp.identity(3, dtype=wp.float32))
        w = wp.abs(share[t, i])
        put_upper(extra, points[t, i], stiffness[t] * w * (whole - 4.0 * w) * wp.identity(3, dtype=wp.float32))


@wp.kernel(module="unique")
def _bulge(x: wp.array[wp.vec3], faces: wp.array[wp.vec3i], bulk: wp.array[float], rest: wp.array[wp.float64], at: int,
           root: wp.array[float], reach: wp.array[wp.int64], areas: Forces):
    """How the volume that a surface encloses grows with each of its points, m^2, and the root of what that costs."""
    i = wp.tid()
    if i < bulk.shape[0]:  # the surfaces of one term, from number `at` on
        root[at + i] = wp.sqrt(bulk[i] / float(rest[i]))
        reach[at + i] = wp.int64(0)
    if i < faces.shape[0]:
        f = faces[i]
        if f[0] != f[1]:
            g = wp.cross(x[f[1]] - x[f[0]], x[f[2]] - x[f[0]]) / 6.0
            for c in range(3):
                add_force(areas, f[c], g)


@wp.func
def area(grown: wp.vec3l):
    return wp.vec3(float(grown[0]), float(grown[1]), float(grown[2])) / FINE


@wp.kernel(module="unique")
def _reach(grown: wp.array[wp.vec3l], whose: wp.array[int], reach: wp.array[wp.int64], level: wp.array2d[wp.int64]):
    i = wp.tid()
    if i < whose.shape[0] and whose[i] >= 0:
        wp.atomic_add(reach, whose[i], wp.int64(wp.rint(wp.length(area(grown[i])) * FINE)))
    if i < level.shape[0] * level.shape[1]:
        level[i // level.shape[1], i % level.shape[1]] = wp.int64(0)


@wp.kernel(module="unique")
def _cells(x: wp.array[wp.vec3], tets: wp.array2d[wp.int32], dm: wp.array[wp.mat33], stiffness: wp.array[wp.vec2],
           tissue: wp.array[wp.vec4], six: wp.array[float], star: wp.array[wp.int64], over: wp.array[int],
           slots: wp.array2d[int], blocks: wp.array2d[wp.int64], extra: wp.array2d[wp.int64]):
    t = wp.tid()
    if tets[t, 0] == tets[t, 1]:
        return
    o = x[tets[t, 0]]
    F = wp.matrix_from_cols(x[tets[t, 1]] - o, x[tets[t, 2]] - o, x[tets[t, 3]] - o) * dm[t]
    mu, lam = stiffness[t][0], stiffness[t][1]
    U, S, V = wp.svd3(F)
    J = S[0] * S[1] * S[2]
    if J < 0.0:
        over[0] = 1
    p = lam * (J - 1.0) - mu
    along = float(0.0)
    if tissue.shape[0] > 0:
        k = tissue[t]
        lam += six[t] * (2.0 * (k[1] * wp.max(J - 1.25, 0.0) + k[0] * wp.max(0.75 - J, 0.0)) + 4.0 * k[2])
        p += six[t] * (k[1] * wp.max(J - 1.25, 0.0) * wp.max(J - 1.25, 0.0) - k[0] * wp.max(0.75 - J, 0.0) * wp.max(0.75 - J, 0.0))
        if k[2] != 0.0:  # how much more room than at rest the cells around the corners have, as the gradient has just found
            dilation = float(-4.0)
            for i in range(4):
                dilation += from_units(star[tets[t, i]])
            p += six[t] * k[2] * dilation
        if wp.ddot(F, F) > 4.5:
            mu += k[3] * (wp.ddot(F, F) - 4.5)
            along = 2.0 * k[3]
    D = dm[t]
    # slopes of the shape functions in the rest axes, turned by V
    b1 = wp.transpose(V) * D[0]
    b2 = wp.transpose(V) * D[1]
    b3 = wp.transpose(V) * D[2]
    b0 = -b1 - b2 - b3
    co = wp.vec3(S[1] * S[2], S[0] * S[2], S[0] * S[1])
    A = along * wp.outer(S, S) + lam * wp.outer(co, co) + wp.mat33(mu, p * S[2], p * S[1], p * S[2], mu, p * S[0], p * S[1], p * S[0], mu)
    E, L = wp.eig3(A)
    r = 0.70710678
    W = Cell()
    for a in range(4):
        g = b0
        if a == 1:
            g = b1
        elif a == 2:
            g = b2
        elif a == 3:
            g = b3
        for k in range(3):
            i, j = (k + 1) % 3, (k + 2) % 3
            stretch = root(L[k]) * (U * wp.vec3(E[0, k] * g[0], E[1, k] * g[1], E[2, k] * g[2]))
            ui, uj = wp.vec3(U[0, i], U[1, i], U[2, i]), wp.vec3(U[0, j], U[1, j], U[2, j])
            shear = root(mu - p * S[k]) * r * (ui * g[j] + uj * g[i])
            turn = root(mu + p * S[k]) * r * (ui * g[j] - uj * g[i])
            for c in range(3):
                W[3 * a + c, 3 * k] = stretch[c]
                W[3 * a + c, 3 * k + 1] = shear[c]
                W[3 * a + c, 3 * k + 2] = turn[c]
    part = within(wp.ddot(W, W))
    if part == 0.0:
        return
    for i in range(4):
        for j in range(4):
            slot = slots[t, 4 * i + j]
            if slot >= 0:
                for a_ in range(3):
                    for c_ in range(3):
                        if i != j or a_ <= c_:
                            v = float(0.0)
                            for k in range(9):
                                v += W[3 * i + a_, k] * W[3 * j + c_, k]
                            add_block(blocks, slot, 3 * a_ + c_, part * v)


@wp.kernel(module="unique")
def _fibres(x: wp.array[wp.vec3], tets: wp.array[wp.vec4i], inverse: wp.array[wp.mat33], law: wp.array[wp.vec3],
            slots: wp.array2d[int], blocks: wp.array2d[wp.int64]):
    """What the fibres of a cell resist that are taut (energy/fibre.py)."""
    t = wp.tid()
    if law[t][0] <= 0.0:
        return
    ids, d = tets[t], inverse[t]
    o = x[ids[0]]
    F = wp.matrix_from_cols(x[ids[1]] - o, x[ids[2]] - o, x[ids[3]] - o) * d
    if not taut(F, law[t]):
        return
    s = drawn(F)
    g = wp.matrix_from_rows(-(d[0] + d[1] + d[2]), d[0], d[1], d[2]) * s.rest
    W = Cell()
    for k in range(3):
        i, j = (k + 1) % 3, (k + 2) % 3
        both = pair_ways(s.size[i], s.size[j], law[t])
        e0, e1, e2 = wp.sqrt(law[t][0] * rise(s.size[k], law[t][1], law[t][2])), wp.sqrt(0.5 * both[0]), wp.sqrt(0.5 * both[1])
        for a in range(4):
            for c in range(3):
                W[3 * a + c, 3 * k] = e0 * s.now[c, k] * g[a, k]
                W[3 * a + c, 3 * k + 1] = e1 * (s.now[c, i] * g[a, j] + s.now[c, j] * g[a, i])
                W[3 * a + c, 3 * k + 2] = e2 * (s.now[c, i] * g[a, j] - s.now[c, j] * g[a, i])
    part = within(wp.ddot(W, W))
    if part == 0.0:
        return
    for i in range(4):
        for j in range(4):
            slot = slots[t, 4 * i + j]
            if slot >= 0:
                for a_ in range(3):
                    for c_ in range(3):
                        if i != j or a_ <= c_:
                            v = float(0.0)
                            for k in range(9):
                                v += W[3 * i + a_, k] * W[3 * j + c_, k]
                            add_block(blocks, slot, 3 * a_ + c_, part * v)


@wp.func
def expected_depth(p: float, was: float, way: float, mass: float, dt: float, radius: float, stiffness: float):
    """How deep a contact is likely to be at the end of the time step, to take its push there as a straight line.

    The push grows with the square of the depth. Where the points are heading, at depth p, it can be a thousand times what
    is needed, and a solve with the slope that it has there brings back only half of that depth. A contact that lasts is
    mostly about as deep as at the start of the time step, `was`. One that is new, or presses harder than before, is at
    least so deep that its push stops a weight `mass` that comes in by `way`: exact for a point by itself."""
    depth = p
    if was > 0.0:
        depth = was
    if way > 0.0 and mass > 0.0:
        stop = wp.sqrt(mass * way * radius / stiffness) / dt
        if was > 0.0 or stop < p:
            depth = wp.max(was, stop)
    return wp.min(wp.min(depth, 2.0 * p), radius)  # from 2 p on the line would pull at p


@wp.func
def line_push(p: float, at: float, radius: float, stiffness: float):
    """The push at depth p on the straight line that touches the true one at depth `at`."""
    return stiffness * at / radius * (2.0 * p - at)


@wp.struct
class Touch:
    """Contacts between surfaces: their corners, the corners' shares, how they resist, and of each point the first PLACES."""
    ids: wp.array[wp.vec4i]
    share: wp.array[wp.vec4]
    hold: wp.array[wp.mat33]
    count: wp.array[int]
    number: wp.array[int]
    places: wp.array2d[int]


@wp.func
def note(touch: Touch, ids: wp.vec4i, w: wp.vec4, hold: wp.mat33):
    at = wp.atomic_add(touch.count, 0, 1)
    if at < touch.ids.shape[0]:
        touch.ids[at] = ids
        touch.share[at] = w
        touch.hold[at] = hold
        for k in range(4):
            wp.atomic_add(touch.number, ids[k], 1)


@wp.func
def pair(ids: wp.vec4i, w: wp.vec4, separation: wp.vec3, x: wp.array[wp.vec3], current: wp.array[wp.vec3], radius: float,
         stiffness: float, friction: float, epsilon: float, touch: Touch, change: Forces, mass: wp.array[float],
         pinned: wp.array[wp.bool], dt: float, sheet: wp.array[int]):
    d = wp.length(separation)
    if d >= radius or d <= 0.0:
        return
    n = separation / d
    slip, before = wp.vec3(0.0), wp.vec3(0.0)
    for k in range(4):
        slip += w[k] * (x[ids[k]] - current[ids[k]])
        before += w[k] * (current[ids[k]] - current[ids[0]])
    _, load = contact_potential(d, radius, stiffness)
    grips = friction * load
    # Friction with the load that the contact had at the start of the time step. Where the points are heading they can be
    # deep in each other, and would stick at once.
    _, was = contact_potential(wp.dot(before, n), radius, stiffness)
    depth = radius - d
    # With solids the rest of the object leans on the points, far more than expected_depth() knows of.
    if sheet.shape[0] > 0 and sheet[ids[0]] + sheet[ids[1]] + sheet[ids[2]] + sheet[ids[3]] > 0:
        deep, light = wp.clamp(radius - wp.dot(before, n), 0.0, radius), float(0.0)
        for k in range(4):
            if not pinned[ids[k]] and mass[ids[k]] > 0.0:
                light += w[k] * w[k] / mass[ids[k]]
        if light > 0.0:
            light = 1.0 / light
        depth = expected_depth(radius - d, deep, wp.dot(before, n) - d, light, dt, radius, stiffness)
        less = (load - line_push(radius - d, depth, radius, stiffness)) * n
        for k in range(4):
            add_force(change, ids[k], w[k] * less)
        if deep <= 0.0:
            _, was = contact_potential(radius - depth, radius, stiffness)
    if was < load:
        grips = friction * was
        less = slip_force(slip, n, friction * (load - was), epsilon)
        for k in range(4):
            add_force(change, ids[k], -w[k] * less)
    note(touch, ids, w, resist_matrix(n, 2.0 * stiffness * depth / radius, grip(slip, n, grips, epsilon)))


@wp.kernel(module="unique")
def _pairs(x: wp.array[wp.vec3], current: wp.array[wp.vec3], faces: wp.array2d[wp.int32], edges: wp.array2d[wp.int32],
           vertices: wp.array[wp.int32], face_ids: wp.array[wp.int32], edge_a: wp.array[wp.int32], edge_b: wp.array[wp.int32],
           radius: float, stiffness: float, friction: float, table: FrictionTable, epsilon: float, edge_epsilon: float,
           counts: wp.array[int], drift: wp.array[wp.int32], bucket_ends: wp.array[wp.int32], bucket_radius: float,
           stride: int, touch: Touch, change: Forces, mass: wp.array[float], pinned: wp.array[wp.bool], dt: float, sheet: wp.array[int]):
    tid = wp.tid()
    count = _contact_bucket_limit(drift, bucket_ends, bucket_radius, radius, 0, int(counts[0]))
    for p in range(tid, count, stride):
        f = int(face_ids[p])
        ids = wp.vec4i(int(vertices[p]), faces[f, 0], faces[f, 1], faces[f, 2])
        hit, s, bary = _vt_cull_and_closest(x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], radius)
        if hit:
            pair(ids, wp.vec4(1.0, -bary[0], -bary[1], -bary[2]), s, x, current, radius, stiffness,
                 pair_friction(friction, table, ids), epsilon, touch, change, mass, pinned, dt, sheet)
    count = _contact_bucket_limit(drift, bucket_ends, bucket_radius, radius, 1, int(counts[1]))
    for p in range(tid, count, stride):
        e, f = int(edge_a[p]), int(edge_b[p])
        ids = wp.vec4i(edges[e, 0], edges[e, 1], edges[f, 0], edges[f, 1])
        hit, s, st = _ee_cull_and_closest(x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], radius, edge_epsilon)
        if hit:
            pair(ids, wp.vec4(1.0 - st[0], st[0], st[1] - 1.0, -st[1]), s, x, current, radius, stiffness,
                 pair_friction(friction, table, ids), epsilon, touch, change, mass, pinned, dt, sheet)


@wp.kernel(module="unique")
def _places(touch: Touch, blocks: wp.array2d[wp.int64], diag: wp.array[int], extra: wp.array2d[wp.int64], taken: wp.array[int]):
    """Give each contact a place at its points. One at a point with too many holds its points where they are instead."""
    p = wp.tid()
    if p >= touch.count[0]:
        return
    ids, w, m = touch.ids[p], touch.share[p], touch.hold[p]
    fits = True
    for k in range(4):
        fits = fits and touch.number[ids[k]] <= _PLACES
    for k in range(4):
        if fits:
            touch.places[ids[k], wp.atomic_add(taken, ids[k], 1)] = 4 * p + k
            put_upper(extra, ids[k], 2.0 * wp.abs(w[k]) * m)
        else:
            put(blocks, diag[ids[k]], 2.0 * wp.abs(w[k]) * m)


@wp.kernel(module="unique")
def _lips(x: wp.array[wp.vec3], first: wp.array[wp.int64], second: wp.array[wp.int64], normal: wp.array[wp.vec3], gap: wp.array[float],
          stiffness: float, touch: Touch):
    """The two sides of a fresh cut where they overlap (engine/physics/lips.py)."""
    p = wp.tid()
    n, a, b = normal[p], int(first[p]), int(second[p])
    if wp.length_sq(n) > 0.0 and wp.dot(x[b] - x[a], n) < gap[p]:
        note(touch, wp.vec4i(a, b, a, b), wp.vec4(-0.5, 0.5, -0.5, 0.5), stiffness * wp.outer(n, n))


@wp.kernel(module="unique")
def _rows(x: wp.array[wp.vec3], current: wp.array[wp.vec3], gradient: wp.array[wp.vec3], mass: wp.array[float], dt: float,
          pinned: wp.array[wp.bool], points: wp.array2d[wp.vec3], shift: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3],
          radius: float, stiffness: float, friction: float, table: FrictionTable, epsilon: float,
          diag: wp.array[int], extra: wp.array2d[wp.int64], change: Forces,
          grown: wp.array[wp.vec3l], whose: wp.array[int], root: wp.array[float], reach: wp.array[wp.int64], bulge: wp.array[wp.vec3],
          level: wp.array2d[wp.int64], touch: Touch, matrix: wp.array[wp.mat33], inverse: wp.array[wp.mat33], right: wp.array[wp.vec3],
          gain: float, old: wp.array[wp.vec3], new: wp.array[wp.vec3], before: wp.array[wp.vec3], first: wp.array[wp.vec3],
          slopes: wp.array[wp.int64], sheet: wp.array[int]):
    """The rows of the matrix from their sums, with inertia and obstacles, and the first sweep."""
    i = wp.tid()
    if i == 0:
        slopes[0] = wp.int64(0)
        slopes[1] = wp.int64(touch.count[0] > touch.ids.shape[0])  # uphill at the end: turned down, and no hard landing
    t = change.total[i]
    change.total[i] = wp.vec3l(wp.int64(0), wp.int64(0), wp.int64(0))
    force = -gradient[i] - wp.vec3(float(t[0]), float(t[1]), float(t[2])) / FINE
    own = mass[i] / (dt * dt) * wp.identity(3, dtype=wp.float32)
    for shape in range(points.shape[1]):
        n = normals[i, shape]
        gap = wp.dot(x[i] - points[i, shape], n)
        _, load = contact_potential(gap, radius, stiffness)
        if load > 0.0:
            mu = friction
            if table.pairs.shape[0] > 0:
                mu = table.pairs[table.ids[i], table.obstacles[shape]]
            slip = x[i] - current[i] - shift[i, shape]
            grips = mu * load
            _, was = contact_potential(gap - wp.dot(slip, n), radius, stiffness)
            depth = radius - gap
            if sheet.shape[0] > 0 and sheet[i] > 0:
                deep = wp.clamp(depth + wp.dot(slip, n), 0.0, radius)
                depth = expected_depth(radius - gap, deep, -wp.dot(slip, n), mass[i], dt, radius, stiffness)
                force -= (load - line_push(radius - gap, depth, radius, stiffness)) * n
                if deep <= 0.0:
                    _, was = contact_potential(radius - depth, radius, stiffness)
            if was < load:
                grips = mu * was
                force += slip_force(slip, n, mu * (load - was), epsilon)
            own += resist_matrix(n, 2.0 * stiffness * depth / radius, grip(slip, n, grips, epsilon))
    parts = matrix[diag[i]]
    own += parts
    matrix[diag[i]] = own
    own += 3.0 * parts  # 4 points in most parts. `extra` has the difference for the others
    for a in range(3):
        for b in range(a, 3):
            more = float(extra[i, 3 * a + b]) / UNIT
            extra[i, 3 * a + b] = wp.int64(0)
            own[a, b] += more
            if a != b:
                own[b, a] += more
    if whose.shape[0] > 0:
        g, s = area(grown[i]), whose[i]
        grown[i] = wp.vec3l(wp.int64(0), wp.int64(0), wp.int64(0))
        bulge[i] = wp.vec3(0.0)
        length = wp.length(g)
        if s >= 0 and length > 0.0:
            whole = float(reach[s]) / FINE  # of all points of the surface
            stiff = root[s] * root[s] * within(root[s] * root[s] * whole * whole)
            bulge[i] = wp.sqrt(stiff) * g
            own += stiff * whole / length * wp.outer(g, g)
    inv = wp.mat33(0.0)
    if not pinned[i] and mass[i] != 0.0:
        inv = wp.inverse(own)
    if touch.count[0] > touch.ids.shape[0]:  # not all contacts are in the matrix: no move, and it is turned down
        force = wp.vec3(0.0)
    before[i] = x[i]
    first[i] = gradient[i]
    inverse[i] = inv
    right[i] = force
    old[i] = wp.vec3(0.0)
    new[i] = gain * (inv * force)
    if whose.shape[0] > 0 and whose[i] >= 0:
        wp.atomic_add(level, 0, whose[i], wp.int64(wp.rint(wp.dot(bulge[i], new[i]) * FINE)))


@wp.func_native(r"""
#if defined(__CUDA_ARCH__)
    // LANES threads share a point: each takes every LANES-th block of its row and of its contacts.
    const int LANES = 8;
    const int i = tid / LANES, lane = tid % LANES;
    const unsigned mates = 0xFFu << (tid % 32 - lane);  // of the 32 threads that run together. The other points branch off
    if (i >= rows.shape[0] - 1) return;
    float x = 0.0f, y = 0.0f, z = 0.0f;
    const int end = rows.data[i + 1];
    for (int s = rows.data[i] + lane; s < end; s += LANES) {
        const wp::mat33 m = matrix.data[s];
        const wp::vec3 v = old.data[columns.data[s]];
        x += m.data[0][0] * v[0] + m.data[0][1] * v[1] + m.data[0][2] * v[2];
        y += m.data[1][0] * v[0] + m.data[1][1] * v[1] + m.data[1][2] * v[2];
        z += m.data[2][0] * v[0] + m.data[2][1] * v[1] + m.data[2][2] * v[2];
    }
    #pragma unroll
    for (int o = LANES / 2; o > 0; o >>= 1) {
        x += __shfl_xor_sync(mates, x, o); y += __shfl_xor_sync(mates, y, o); z += __shfl_xor_sync(mates, z, o);
    }
    const int count = number.data[i];
    float cx = 0.0f, cy = 0.0f, cz = 0.0f;
    if (count > 0 && count <= PLACES) {  // whole numbers: a point's contacts have no fixed order
        long long a = 0, b = 0, c = 0;
        for (int at = lane; at < count; at += LANES) {
            const int e = places.data[i * PLACES + at], p = e / 4, k = e % 4;
            const wp::vec4i ids = pair_ids.data[p];
            const wp::vec4 w = share.data[p];
            wp::vec3 r(0.0f);
            for (int j = 0; j < 4; ++j) { const wp::vec3 v = old.data[ids[j]]; r[0] += w[j] * v[0]; r[1] += w[j] * v[1]; r[2] += w[j] * v[2]; }
            const wp::mat33 m = hold.data[p];
            const float g = w[k] * 1099511627776.0f;
            a += llrintf(g * (m.data[0][0] * r[0] + m.data[0][1] * r[1] + m.data[0][2] * r[2]));
            b += llrintf(g * (m.data[1][0] * r[0] + m.data[1][1] * r[1] + m.data[1][2] * r[2]));
            c += llrintf(g * (m.data[2][0] * r[0] + m.data[2][1] * r[1] + m.data[2][2] * r[2]));
        }
        #pragma unroll
        for (int o = LANES / 2; o > 0; o >>= 1) {
            a += __shfl_xor_sync(mates, a, o); b += __shfl_xor_sync(mates, b, o); c += __shfl_xor_sync(mates, c, o);
        }
        cx = (float)a / 1099511627776.0f; cy = (float)b / 1099511627776.0f; cz = (float)c / 1099511627776.0f;
    }
    if (lane == 0) {
        const wp::vec3 f = right.data[i], o = old.data[i], q = fresh.data[i];
        x = f[0] - x - cx; y = f[1] - y - cy; z = f[2] - z - cz;
        const int s = whose.shape[0] > 0 ? whose.data[i] : -1;
        if (s >= 0) {
            const wp::vec3 g = bulge.data[i];
            const float v = (float)level.data[turn * level.shape[1] + s] / 1099511627776.0f;
            x -= g[0] * v; y -= g[1] * v; z -= g[2] * v;
        }
        const wp::mat33 m = inverse.data[i];
        fresh.data[i] = wp::vec3(o[0] + keep * (o[0] - q[0]) + gain * (m.data[0][0] * x + m.data[0][1] * y + m.data[0][2] * z),
                                 o[1] + keep * (o[1] - q[1]) + gain * (m.data[1][0] * x + m.data[1][1] * y + m.data[1][2] * z),
                                 o[2] + keep * (o[2] - q[2]) + gain * (m.data[2][0] * x + m.data[2][1] * y + m.data[2][2] * z));
        if (s >= 0) {
            const wp::vec3 g = bulge.data[i], v = fresh.data[i];
            const long long part = llrintf((g[0] * v[0] + g[1] * v[1] + g[2] * v[2]) * 1099511627776.0f);
            atomicAdd((unsigned long long*)&level.data[(turn + 1) * level.shape[1] + s], (unsigned long long)part);
        }
    }
#endif
""".replace("PLACES", str(PLACES)))
def _sweep_row(tid: int, rows: wp.array[int], columns: wp.array[int], matrix: wp.array[wp.mat33], inverse: wp.array[wp.mat33],
               right: wp.array[wp.vec3], number: wp.array[int], places: wp.array[int], pair_ids: wp.array[wp.vec4i],
               share: wp.array[wp.vec4], hold: wp.array[wp.mat33], whose: wp.array[int], bulge: wp.array[wp.vec3],
               level: wp.array2d[wp.int64], old: wp.array[wp.vec3], fresh: wp.array[wp.vec3], turn: int, keep: float, gain: float): ...


@wp.kernel(grid_stride=False, module="unique")
def _sweep(rows: wp.array[int], columns: wp.array[int], matrix: wp.array[wp.mat33], inverse: wp.array[wp.mat33],
           right: wp.array[wp.vec3], number: wp.array[int], places: wp.array[int], pair_ids: wp.array[wp.vec4i],
           share: wp.array[wp.vec4], hold: wp.array[wp.mat33], whose: wp.array[int], bulge: wp.array[wp.vec3],
           level: wp.array2d[wp.int64], old: wp.array[wp.vec3], fresh: wp.array[wp.vec3], turn: int, keep: float, gain: float):
    """fresh: the moves before the last ones, then the next ones."""
    _sweep_row(wp.tid(), rows, columns, matrix, inverse, right, number, places, pair_ids, share, hold, whose, bulge, level, old, fresh, turn, keep,
               gain)


@wp.kernel(module="unique")
def _stop(x: wp.array[wp.vec3], points: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3], radius: float, move: wp.array[wp.vec3]):
    """What touches no obstacle yet gets no nearer than where one begins to push, as the matrix does not know of it."""
    i = wp.tid()
    m = move[i]
    for shape in range(points.shape[1]):
        n = normals[i, shape]
        gap = wp.dot(x[i] - points[i, shape], n)
        deeper = radius - gap - wp.dot(m, n)
        if gap >= radius and deeper > 0.0:
            m += deeper * n
    move[i] = m


@wp.kernel(module="unique")
def _settle(blocks: wp.array2d[wp.int64], rows: wp.array[int], mirror: wp.array[int], matrix: wp.array[wp.mat33]):
    """The sums become blocks, and those below the diagonal the mirror images of the ones above."""
    s = wp.tid()
    if s >= rows[rows.shape[0] - 1] or mirror[s] < s:
        return
    m = wp.mat33(0.0)
    for i in range(3):
        for j in range(3):
            m[i, j] = float(blocks[s, 3 * i + j]) / UNIT
            blocks[s, 3 * i + j] = wp.int64(0)
    if mirror[s] == s:
        m = wp.mat33(m[0, 0], m[0, 1], m[0, 2], m[0, 1], m[1, 1], m[1, 2], m[0, 2], m[1, 2], m[2, 2])
    matrix[s] = m
    matrix[mirror[s]] = wp.transpose(m)


@wp.func
def joules(v: float):
    if not v < _MUCH:  # also what is not a number
        v = _MUCH
    return wp.int64(wp.rint(wp.max(v, -_MUCH) * JOULE))


@wp.kernel(module="unique")
def _weigh(before: wp.array[wp.vec3], after: wp.array[wp.vec3], first: wp.array[wp.vec3], then: wp.array[wp.vec3], pinned: wp.array[wp.bool],
           slopes: wp.array[wp.int64], touch: Touch, taken: wp.array[int]):
    """How steeply the energy changes along the move, where it begins and where it ends."""
    i = wp.tid()
    touch.number[i] = 0  # for the next solve
    taken[i] = 0
    if i == 0:
        touch.count[0] = 0
    if not pinned[i]:
        move = after[i] - before[i]
        wp.atomic_add(slopes, 0, joules(wp.dot(first[i], move)))
        wp.atomic_add(slopes, 1, joules(wp.dot(then[i], move)))


@wp.kernel
def _whether(condition: wp.array[int], pause: wp.array[int], due: wp.array[int], status: wp.array[int], done: int, limit: int, counts: wp.array[int],
             v: wp.array[wp.vec3d], before: wp.array[wp.vec3d], held: wp.array[int], dt: float, damping: float, gravity: float):
    """Whether this step begins with a solve. Where solves were turned down of late they are left out for a while."""
    due[0] = 0
    if condition[0] == 0 or status[done] > 0:  # a step that is gone on with had its solve, and keeps its limit
        return
    due[0] = wp.int32(pause[0] == 0)
    if pause[0] > 0:
        pause[0] -= 1
        status[limit] += WITHOUT
        counts[_OUT] += 1
        return
    pause[2] = 0  # iterations that it gets already
    for i in range(v.shape[0]):
        # What it gained in the last step. Its velocity has just been damped for this one.
        a = wp.vec3(v[i] / wp.float64(damping) - before[i]) / dt
        if held[i] == 0 and wp.min(wp.length(a), wp.length(a + wp.vec3(0.0, gravity, 0.0))) > EASY:
            pause[2] = wp.clamp(PUSHED - status[limit], 0, WITHOUT)
    status[limit] += pause[2]
    counts[_PUSHED] += wp.int32(pause[2] > 0)


@wp.kernel(module="unique")
def _turn_down(before: wp.array[wp.vec3], candidate: wp.array[wp.vec3], first: wp.array[wp.vec3], gradient: wp.array[wp.vec3],
               slopes: wp.array[wp.int64], status: wp.array[int], limit: int, wanted: wp.array[int], over: wp.array[int], stale: wp.array[int],
               counts: wp.array[int], pause: wp.array[int]):
    i = wp.tid()
    # Twice what the energy rises by, if it curves alike all along, is the sum of the slopes.
    down = slopes[0] + slopes[1] > wp.int64(0)
    if down:
        candidate[i] = before[i]
        gradient[i] = first[i]
    if i == 0:
        stale[0] = wp.int32(down and wanted[0] != 0)  # the contacts were looked for anew where the move led
        # A hard landing: points are heading so deep into the floor that cells turn over, or that the move fell far short.
        if over[0] != 0 or slopes[1] * SHORT < slopes[0]:
            status[limit] += HARD - pause[2]
            counts[_HARD] += 1
            counts[_PUSHED] -= wp.int32(pause[2] > 0)  # each step counts once
        elif down:
            status[limit] += WITHOUT - pause[2]
            counts[_DOWN] += 1
            counts[_PUSHED] -= wp.int32(pause[2] > 0)
        over[0] = 0
        if down:  # twice as long as the last time
            pause[1] = wp.clamp(2 * pause[1], 1, LONGEST)
            pause[0] = pause[1]
        else:
            pause[1] /= 2


# A second solve (SolverConfig.second_solve). Thin cloth that folds bends so much within one time step that the first solve
# hardly helps. The force left over then does work on it in step after step, and a loose cloth climbs into the air.


@wp.kernel
def _work(before: wp.array[wp.vec3], now: wp.array[wp.vec3], gradient: wp.array[wp.vec3], whole: wp.array[int], work: wp.array[wp.int64]):
    """What the force left over does along the move of this time step, for each soft object."""
    i = wp.tid()
    if whole[i] >= 0:
        wp.atomic_add(work, whole[i], joules(wp.dot(gradient[i], now[i] - before[i])))


@wp.kernel
def _much(work: wp.array[wp.int64], most: wp.array[wp.int64], again: wp.array[int]):
    i = wp.tid()
    if work[i] > most[i] or -work[i] > most[i]:
        again[0] = 1
    work[i] = wp.int64(0)


@wp.kernel
def _begin_second(again: wp.array[int], pause: wp.array[int], kept: wp.array[int], status: wp.array[int], limit: int,
                   counts: wp.array[int]):
    """What _turn_down says of the second solve is for _after_second only."""
    if again[0] == 0:
        return
    for k in range(3):
        kept[k] = pause[k]
    kept[3] = status[limit]
    kept[4] = counts[_DOWN]
    kept[5] = counts[_HARD]
    kept[6] = counts[_PUSHED]
    pause[0] = 0
    counts[_SECOND] += 1


@wp.kernel
def _after_second(pause: wp.array[int], kept: wp.array[int], status: wp.array[int], limit: int, usual: int, counts: wp.array[int]):
    """If it was turned down the step gets more iterations, unless it has them already. The next step's first solve is made
    or left out as if there had been no second."""
    status[limit] = kept[3]
    if pause[0] > 0:
        counts[_SECOND + 1] += 1
        if kept[3] <= usual:
            status[limit] += WITHOUT
    for k in range(3):
        pause[k] = kept[k]
    counts[_DOWN] = kept[4]
    counts[_HARD] = kept[5]
    counts[_PUSHED] = kept[6]


def room_for(blocks, soft):
    """How many blocks a matrix gets whose mesh is going to change. blocks: of each point now. soft: which have mass.
    The spare points can all become soft ones, with as many as those have, and a third more. Rigid objects stay as they are."""
    most, soft_ones, spare = int(blocks.sum()), int(blocks[soft].sum()), int((~soft & (blocks == 1)).sum())
    return most + int(0.3 * soft_ones + 1.3 * soft_ones * spare / max(int(soft.sum()), 1))


class Linear:
    """The buffers for one solver. Captured graphs hold their addresses."""

    def __init__(self, solver):
        model = solver.model
        device, n = model.rest.device, len(model.rest)
        self.device, self.n = device, n
        elements = self.elements(solver)
        make = lambda *shape, dtype=torch.float32: torch.zeros(shape, dtype=dtype, device=device)
        whole = torch.int32
        self.rows, self.columns, self.diag = make(n + 1, dtype=whole), None, make(n, dtype=whole)
        self.parts = [(kind, term, len(e)) for kind, term, e in elements]
        self.slots = [make(len(e), e.shape[1] ** 2, dtype=whole) for _, _, e in elements]
        each = self.fit_blocks(elements)  # to learn how many there are
        self.most = int(self.count)
        if solver.room is not None:
            self.most = room_for(each, model.vertex_mass > 0)
        self.columns, self.mirror = make(self.most, dtype=whole), make(self.most, dtype=whole)
        self.blocks, self.matrix = make(self.most, 9, dtype=torch.int64), make(self.most, 3, 3)
        self.extra, self.inverse = make(n, 9, dtype=torch.int64), make(n, 3, 3)
        self.move, self.other, self.right, self.before, self.first = (make(n, 3) for _ in range(5))
        self.touching = dict(ids=make(MOST, 4, dtype=whole), share=make(MOST, 4), hold=make(MOST, 3, 3), count=make(1, dtype=whole),
                             number=make(n, dtype=whole), places=make(n, PLACES, dtype=whole))
        self.over = make(1, dtype=whole)  # whether a cell is turned over
        self.taken, self.slopes, self.stale = make(n, dtype=whole), make(2, dtype=torch.int64), make(1, dtype=whole)
        self.pause, self.due = make(3, dtype=whole), make(1, dtype=whole)  # steps to leave out, how many it was the last time, _whether
        self.touch = Touch()
        for (k, a), kind in zip(self.touching.items(), (wp.vec4i, wp.vec4, wp.mat33, None, None, None)):
            setattr(self.touch, k, from_torch(a, dtype=kind))
        self.sum, self.grow = Sum(n, device), Sum(n, device)
        cells = len(model.tets) if any(kind == "cells" for kind, _, _ in elements) else 0
        self.stiffness = make(cells, 2)
        # For each tissue term what it adds to each of the model's cells.
        self.more = [(make(cells, 4), make(cells)) for term in self.terms(solver, "tissue") if term.cells]
        self.none = make(0, dtype=torch.int64), make(0, 4), make(cells if len(self.more) > 1 else 0, 2)
        surfaces = sum(term.surfaces for term in self.terms(solver, "tissue"))
        self.whose, self.bulge = make(n if surfaces else 0, dtype=whole), make(n if surfaces else 0, 3)
        self.root, self.reach = make(surfaces), make(surfaces, dtype=torch.int64)
        self.level = make(SWEEPS if surfaces else 0, surfaces, dtype=torch.int64)
        self.shares = [make(*e.shape) if kind == "ties" else None for kind, _, e in elements]
        self.tied = [make(*e.shape, dtype=whole) if kind == "ties" else None for kind, _, e in elements]
        self.pull = [make(len(e)) if kind == "ties" else None for kind, _, e in elements]
        # If contacts are taken at their expected depth: 1 at free points of sheets, -4 at pinned ones, else 0.
        self.sheet = make(n if solver.config.expected_contact_depth else 0, dtype=whole)
        self.again = None  # a flag for a second solve
        if solver.config.second_solve:
            self.again, self.kept = make(1, dtype=whole), make(7, dtype=whole)
            self.whole, self.work, self.much = make(n, dtype=whole), make(n, dtype=torch.int64), make(n, dtype=torch.int64)
        self.fit(solver)

    @staticmethod
    def terms(solver, kind):
        """The energy terms of this kind around the solver's own, the outermost first."""
        term, found = solver.energy, []
        while term is not None:
            if getattr(type(term), "in_matrix", None) == kind:
                found.append(term)
            term = getattr(term, "base", None)
        return found

    def elements(self, solver):
        """Of all that ties points together: its kind, its energy term, and the points of each."""
        model, none = solver.model, None
        out = [("cells", none, model.tets)]
        if solver.base_energy.has_cloth_elasticity:
            out += [("faces", none, model.faces), ("hinges", none, model.bending_indices)]
        out += [(kind, term, term.faces) for kind in ("rubber", "firm", "threads") for term in self.terms(solver, kind)]
        out += [("fibre", term, term.tets) for term in self.terms(solver, "fibre")]
        for term in self.terms(solver, "ties") + self.terms(solver, "stitches"):
            out += [("ties", term, points) for points, *_ in term.ties()]
        return [(kind, term, e.long()) for kind, term, e in out if e is not None and len(e)]

    @torch.no_grad()
    def fit_blocks(self, elements):
        """Which blocks the matrix has, and into which of them each kind adds."""
        n, device = self.n, self.device
        keys = [torch.arange(n, device=device) * (n + 1)]
        keys += [(e[:, :, None] * n + e[:, None, :]).reshape(-1) for _, _, e in elements]
        every = torch.cat(keys)
        every, order = (every.int() if n < 46340 else every).sort()  # half the time where n * n fits
        new = torch.ones_like(every, dtype=torch.bool)
        new[1:] = every[1:] != every[:-1]
        place = new.cumsum(0) - 1
        self.count = place[-1] + 1
        if self.columns is None:
            return torch.bincount(every[new].long() // n, minlength=n)  # of each point
        # Too many for the arrays: solver.fitted() asks for the count, and has the solver replaced.
        place.clamp_max_(self.most - 1)
        self.columns.zero_().scatter_(0, place, (every % n).int())
        rows = torch.zeros(n + 1, dtype=torch.int64, device=device).index_add_(0, every // n + 1, new.long()).cumsum(0)
        self.rows.copy_(rows.clamp_max(self.most))
        last = torch.iinfo(every.dtype).max  # for what is spare
        blocks = torch.full((self.most,), last, dtype=every.dtype, device=device).scatter_(0, place, every)
        across = torch.searchsorted(blocks, torch.where(blocks < last, (blocks % n) * n + blocks // n, 0))
        self.mirror.copy_(across.clamp_max(self.most - 1))
        above = torch.where(every % n >= every // n, place, -1)
        slots = torch.empty_like(place).scatter_(0, order, above).int()
        for to, part in zip((self.diag, *self.slots), slots.split([len(k) for k in keys])):
            to.copy_(part.reshape(to.shape))

    @torch.no_grad()
    def fit(self, solver):
        """Take the solver's mesh. All arrays keep their length, and nothing here waits for the GPU."""
        model, n, device = solver.model, self.n, self.device
        elements = self.elements(solver)
        self.fit_blocks(elements)
        if len(self.stiffness):
            t = solver.built_in
            own = getattr(t, "_stiffness", None)
            self.stiffness.copy_(t._volume[:, None] * t._volume.new_tensor([[t.mu, t.lam]]) if own is None else own)
        tissue = self.terms(solver, "tissue")
        for (more, six), term in zip(self.more, [term for term in tissue if term.cells]):
            # Which of the model's cells each of the term's is.
            key = lambda q: (q[:, 0].long() * n + q[:, 1]) * n + q[:, 2]
            mine, order = key(model.tets).sort()
            at = order[torch.searchsorted(mine, key(term.tets))]
            more.zero_()[at], six.fill_(1.0)[at] = term.stiffness, term.six
        if len(self.whose):
            whose, first = torch.full((n,), -1, dtype=torch.int64, device=device), 0
            for term in tissue:
                if term.surfaces:  # a point on two of them counts to the last
                    whose.scatter_reduce_(0, term.faces.long().flatten(), term.owner.long().repeat_interleave(3) + first, "amax")
                    first += term.surfaces
            self.whose.copy_(whose)
        ties = iter([t for kind in ("ties", "stitches") for term in self.terms(solver, kind) for t in term.ties() if len(t[0])])
        for (kind, _, _), tied, shares, pull in zip(elements, self.tied, self.shares, self.pull):
            if kind == "ties":
                for to, part in zip((tied, shares, pull), next(ties)):
                    to.copy_(part)
        if len(self.sheet):
            self.sheet.copy_(~model.pinned.reshape(-1) & (model.vertex_mass.reshape(-1) > 0))
            if model.tets is not None:
                solid = torch.zeros_like(self.sheet)
                solid.scatter_reduce_(0, model.tets.long().flatten(), (model.tet_volume.reshape(-1) > 0).to(solid.dtype).repeat_interleave(4), "amax")
                self.sheet.mul_(1 - solid)
            # Points of rigid bodies are pinned here, but a loose body gives way. No contact with one, nor with another pin.
            self.sheet.sub_(4 * model.pinned.reshape(-1).to(self.sheet.dtype))
        if self.again is not None:
            self._fit_second(model)
        self.pause.zero_()  # as in a new solver
        self.current = True

    def _fit_second(self, model):
        """Of each point its object, or -1 where it cannot move. Of each object how much work is much."""
        piece, _ = pieces(model, ROUNDS)
        mass = model.vertex_mass.reshape(-1).double()
        free = ~model.pinned.reshape(-1) & (mass > 0)
        self.whole.copy_(torch.where(free, piece, -1))
        self.much.zero_().index_add_(0, piece, (torch.where(free, mass, 0.0) * 9.81 * HEIGHT * JOULE).round().long())

    def launch(self, kernel, count, inputs):
        if count:
            with wp.ScopedStream(warp_stream(self.device), sync_enter=False, sync_exit=False):
                wp.launch(kernel, count, inputs=inputs, device=str(self.device))

    def whether(self, solver, condition, status, done, limit):
        """A flag for whether this step begins with a solve. If not, it gets the iterations that the solve stands for."""
        t, bodies, config = from_torch, solver.bodies, solver.model.config
        none = torch.zeros((0, 3), dtype=torch.float64, device=self.device)
        v, before, held = (none, none, self.stale[:0]) if bodies is None else (bodies.t[k] for k in ("v", "before", "held"))
        self.launch(_whether, 1, [condition, t(self.pause), t(self.due), status, done, limit, t(solver.guard.counts), t(v, dtype=wp.vec3d),
                                  t(before, dtype=wp.vec3d), t(held), config.dt, math.exp(-config.damping_rate * config.dt), config.gravity])
        return t(self.due)

    def solve(self, solver, x, start, gradient, planes, pairs, pair_counts, *, body_stiffness=None, cloth_stiffness=None):
        """The move of every point from x, where the energy has this gradient. It remembers both for weigh()."""
        v, t = lambda a: from_torch(a, dtype=wp.vec3), from_torch
        energy, config, material = solver.base_energy, solver.model.config, solver.model.material
        body_stiffness = config.body_contact_stiffness if body_stiffness is None else body_stiffness
        cloth_stiffness = config.cloth_contact_stiffness if cloth_stiffness is None else cloth_stiffness
        mass, faces, dm, area, hinges, bend, edges = energy.static
        blocks, extra = t(self.blocks), t(self.extra)
        for k, (kind, term, count) in enumerate(self.parts):
            into = [t(self.slots[k]), blocks, extra]
            if kind == "faces":
                ke = material.tri_ke
                self.launch(_faces, count, [v(x), faces, dm, area, ke, material.tri_ka + ke, 0.0, energy.own_wp, *into])
            elif kind == "hinges":
                self.launch(_hinges, count, [v(x), hinges, bend, *into])
            elif kind == "cells":
                b = solver.built_in
                fine = [(t(more, dtype=wp.vec4), t(six), t(term.star))
                        for (more, six), term in zip(self.more, [term for term in self.terms(solver, "tissue") if term.cells])]
                for i, parts in enumerate(fine or [(t(self.none[1], dtype=wp.vec4), t(self.none[1][:, 0]), t(self.none[0]))]):
                    own = self.none[2] if i else self.stiffness  # once
                    self.launch(_cells, count, [v(x), b._tets_wp, b._dm_inv_wp, t(own, dtype=wp.vec2), *parts, t(self.over), *into])
            elif kind == "rubber":
                self.launch(_rubber, count, [v(x), t(term.faces), t(term.inverse, dtype=wp.mat22), t(term.weight), float(term.limit), *into])
            elif kind == "fibre":
                self.launch(_fibres, count, [v(x), *(t(a, dtype=kind) for a, kind in term.inputs()), *into[:2]])
            elif kind == "firm":
                self.launch(_firm, count, [v(x), *(t(a, dtype=kind) for a, kind in term.inputs()), *into])
            elif kind == "threads":
                self.launch(_threads, count, [v(x), *(t(a, dtype=kind) for a, kind in term.inputs()), *into])
            else:
                self.launch(_ties, count, [t(self.tied[k]), t(self.shares[k]), t(self.pull[k]), *into])
        grown, whose, first = self.grow.total[:len(self.whose)], t(self.whose), 0
        for term in self.terms(solver, "tissue"):
            if term.surfaces:
                self.launch(_bulge, max(len(term.faces), term.surfaces), [
                    v(x), t(term.faces, dtype=wp.vec3i), t(term.bulk), t(term.volume_rest), first, t(self.root), t(self.reach), self.grow.forces])
                first += term.surfaces
        if first:
            self.launch(_reach, max(self.n, self.level.numel()), [t(grown, dtype=wp.vec3l), whose, t(self.reach), t(self.level)])
        empty = torch.zeros((0, 0, 3), device=self.device)
        body = [empty] * 3 if planes is None else [planes.collision_points, planes.collision_displacement, planes.collision_normals]
        friction = material.friction if material.cloth_friction is None else material.cloth_friction
        epsilon, diag, touch = config.friction_eps * config.dt, t(self.diag), self.touching
        stride = min(max(len(pairs.vertex_ids), len(pairs.edge_a), 1), 84 * 4 * 64)
        self.launch(_pairs, stride, [v(x), v(start), faces, edges, t(pairs.vertex_ids), t(pairs.face_ids), t(pairs.edge_a), t(pairs.edge_b),
                                     config.cloth_contact_radius, cloth_stiffness, friction, energy.friction_table,
                                     epsilon, solver.config.edge_eps, t(pair_counts), energy._drift_stats_wp, t(pairs.bucket_ends),
                                     float(pairs.bucket_radius), stride, self.touch, self.sum.forces, mass, t(solver.model.pinned), config.dt, t(self.sheet)])
        for lips in self.terms(solver, "lips"):
            self.launch(_lips, len(lips.first), [v(x), t(lips.first), t(lips.second), v(lips.normal), t(lips.gap), float(lips.stiffness), self.touch])
        for term in self.terms(solver, "lines"):
            term.lines.note(solver, self.touch, x, start, pairs, pair_counts)
        self.launch(_places, MOST, [self.touch, blocks, diag, extra, t(self.taken)])
        rows, matrix, inverse = t(self.rows), t(self.matrix, dtype=wp.mat33), t(self.inverse, dtype=wp.mat33)
        self.launch(_settle, len(self.blocks), [blocks, rows, t(self.mirror), matrix])
        # Chebyshev iterations for eigenvalues between `low` and 1.
        low = (REACH / SWEEPS) ** 2
        middle, half = (1 + low) / 2, (1 - low) / 2
        share = half / middle
        old, new = self.other, self.move
        self.launch(_rows, self.n, [v(x), v(start), v(gradient), mass, config.dt, t(solver.model.pinned), *map(v, body), config.body_contact_radius,
                                    body_stiffness, material.friction, energy.friction_table, epsilon, diag, extra,
                                    self.sum.forces, t(grown, dtype=wp.vec3l), whose, t(self.root), t(self.reach), v(self.bulge), t(self.level),
                                    self.touch, matrix, inverse, v(self.right), 1 / middle,
                                    v(old), v(new), v(self.before), v(self.first), t(self.slopes), t(self.sheet)])
        fixed = [rows, t(self.columns), matrix, inverse, v(self.right), t(self.taken), t(touch["places"].reshape(-1)),
                 t(touch["ids"], dtype=wp.vec4i), t(touch["share"], dtype=wp.vec4), t(touch["hold"], dtype=wp.mat33), whose, v(self.bulge),
                 t(self.level)]
        for turn in range(SWEEPS - 1):
            old, new = new, old
            following = 1 / (2 * middle / half - share)
            self.launch(_sweep, (8 * self.n + 255) // 256 * 256, [*fixed, v(old), v(new), turn, following * share, 2 * following / half])
            share = following
        if planes is not None:
            self.launch(_stop, self.n, [v(x), v(body[0]), v(body[2]), config.body_contact_radius, v(new)])
        return new

    def weigh(self, solver, x, gradient, status, limit, wanted):
        """Go back to where solve() began if the move, with what the limiter left of it, makes the energy rise.
        x: where it led, and the gradient there. Both become those of the point chosen.
        Returns a flag for whether the contacts must be looked for again."""
        v, t = lambda a: from_torch(a, dtype=wp.vec3), from_torch
        self.launch(_weigh, self.n, [v(self.before), v(x), v(self.first), v(gradient), t(solver.model.pinned), t(self.slopes), self.touch,
                                       t(self.taken)])
        self.launch(_turn_down, self.n, [v(self.before), v(x), v(self.first), v(gradient), t(self.slopes), status, limit, wanted, t(self.over), t(self.stale),
                                         t(solver.guard.counts), t(self.pause)])
        return self.stale

    def look(self, solver, before, now, gradient, status, limit):
        """A flag for whether the step gets a second solve, 3 iterations after the first: if the force that is left over,
        this gradient, has done much work on any soft object since the step began. That is energy from nowhere. Neither
        the size of the cells nor how stiff they are is in it. Rigid bodies and pinned points do not count."""
        v, t = lambda a: from_torch(a, dtype=wp.vec3), from_torch
        self.again.zero_()
        self.launch(_work, self.n, [v(before), v(now), v(gradient), t(self.whole), t(self.work)])
        self.launch(_much, self.n, [t(self.work), t(self.much), t(self.again)])
        self.launch(_begin_second, 1, [t(self.again), t(self.pause), t(self.kept), status, limit, t(solver.guard.counts)])
        return t(self.again)

    def after_second(self, solver, status, limit):
        t = from_torch
        self.launch(_after_second, 1, [t(self.pause), t(self.kept), status, limit, solver.config.iterations, t(solver.guard.counts)])
