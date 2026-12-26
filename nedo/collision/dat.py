# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Adapted and modified from Newton (https://github.com/newton-physics/newton).

from dataclasses import dataclass

import torch
import warp as wp

from ..state import ContactSnapshot
from ..warp_utils import KernelLauncher, from_torch, pair_threads, warp_stream
from .separators import ee_division_plane, plane_truncation_t, separation_eps, vt_division_plane

wp.set_module_options({"enable_backward": False})


# Conservative slack for division_plane's 5% minimum ratio (1 / (1 - 0.05) ~= 1 / 0.94).
_MARGIN_SCALE = wp.constant(1.0 / 0.94)
_ORD_POS_INF = wp.constant(0x7F800000)
_ORD_NEG_INF = wp.constant(-0x7F800001)  # float_to_ord(-inf) == (int32)0x807FFFFF
_SURV_CAP = 2_097_152


@dataclass(frozen=True)
class Projection:
    positions: torch.Tensor
    needs_refresh: torch.Tensor


@wp.func_native(r"""
#if defined(__CUDA_ARCH__)
    uint16_t lx, hx, ly, hy, lz, hz;
    asm("cvt.rm.f16.f32 %0, %1;" : "=h"(lx) : "f"(lo[0]));
    asm("cvt.rm.f16.f32 %0, %1;" : "=h"(hx) : "f"(-hi[0]));
    asm("cvt.rm.f16.f32 %0, %1;" : "=h"(ly) : "f"(lo[1]));
    asm("cvt.rm.f16.f32 %0, %1;" : "=h"(hy) : "f"(-hi[1]));
    asm("cvt.rm.f16.f32 %0, %1;" : "=h"(lz) : "f"(lo[2]));
    asm("cvt.rm.f16.f32 %0, %1;" : "=h"(hz) : "f"(-hi[2]));
    uint32_t px = (uint32_t)lx | ((uint32_t)hx << 16u);
    uint32_t py = (uint32_t)ly | ((uint32_t)hy << 16u);
    uint32_t pz = (uint32_t)lz | ((uint32_t)hz << 16u);
    int32_t mw = __float_as_int(motion);
    return wp::vec4i((int32_t)px, (int32_t)py, (int32_t)pz, mw);
#else
    union { float f; int32_t i; } u;
    u.f = motion;
    return wp::vec4i(0, 0, 0, u.i);
#endif
""")
def _pack_aabb_fp16(lo: wp.vec3, hi: wp.vec3, motion: wp.float32) -> wp.vec4i: ...


@wp.func_native(r"""
#if defined(__CUDA_ARCH__)
    if (((b0[3] | b1[3]) & 0x7FFFFFFF) == 0) return 1;
    uint32_t a0 = (uint32_t)b0[0];
    uint32_t c0 = __byte_perm((uint32_t)b1[0], 0u, 0x1032u) ^ 0x80008000u;
    uint32_t a1 = (uint32_t)b0[1];
    uint32_t c1 = __byte_perm((uint32_t)b1[1], 0u, 0x1032u) ^ 0x80008000u;
    uint32_t a2 = (uint32_t)b0[2];
    uint32_t c2 = __byte_perm((uint32_t)b1[2], 0u, 0x1032u) ^ 0x80008000u;
    uint32_t r0, r1, r2;
    asm("set.gt.f16x2.f16x2 %0, %1, %2;" : "=r"(r0) : "r"(a0), "r"(c0));
    asm("set.gt.f16x2.f16x2 %0, %1, %2;" : "=r"(r1) : "r"(a1), "r"(c1));
    asm("set.gt.f16x2.f16x2 %0, %1, %2;" : "=r"(r2) : "r"(a2), "r"(c2));
    return ((r0 | r1 | r2) != 0u) ? 1 : 0;
#else
    return (((b0[3] | b1[3]) & 0x7FFFFFFF) == 0) ? 1 : 0;
#endif
""")
def _boxes_separated_or_static(b0: wp.vec4i, b1: wp.vec4i) -> wp.int32: ...


@wp.func_native(r"""
#if defined(__CUDA_ARCH__)
    int s2_bits = stats.data[1];
    if (s2_bits == 0) return 0;
    if (bucket_ends.shape[0] < 32 || bucket_radius <= 0.0f) return total;
    float d2 = __int_as_float(stats.data[0]);
    float s2 = __int_as_float(s2_bits);
    float sc = __int_as_float(stats.data[2]);
    if (!isfinite(d2) || !isfinite(s2) || !isfinite(sc)) return total;
    auto ord_to_f = [](int o) { return __int_as_float((o >= 0) ? o : (o ^ 0x7FFFFFFF)); };
    float wx = ord_to_f(stats.data[6]) - ord_to_f(stats.data[3]);
    float wy = ord_to_f(stats.data[7]) - ord_to_f(stats.data[4]);
    float wz = ord_to_f(stats.data[8]) - ord_to_f(stats.data[5]);
    float w_rel = sqrtf(fmaxf(0.0f, wx * wx + wy * wy + wz * wz));
    float d_bound = 2.0f * sqrtf(d2);
    if (isfinite(w_rel) && w_rel < d_bound) d_bound = w_rel;
    float s_max = sqrtf(s2);
    float eps = fmaxf(1.0e-6f, 4.0f * 1.1920929e-7f * sc);
    // Exact conservative cutoff: gap >= d_ref - min(2*D_max, W_rel);
    // if gap > 2*S_max + 20*eps (+ slack), plane_truncation_t == 1.0 identically for all 4 vertices.
    float cutoff = (d_bound + 2.0f * s_max) * 1.001f + 68.0f * eps + 1.0e-5f * sc;
    static const float fracs[16] = {
        0.0f, 0.10f, 0.15f, 0.20f, 0.25f, 0.30f, 0.36f, 0.42f,
        0.48f, 0.54f, 0.60f, 0.66f, 0.72f, 0.78f, 0.85f, 0.92f
    };
    int k = 0;
    if (fracs[k + 8] * bucket_radius <= cutoff) k += 8;
    if (fracs[k + 4] * bucket_radius <= cutoff) k += 4;
    if (fracs[k + 2] * bucket_radius <= cutoff) k += 2;
    if (fracs[k + 1] * bucket_radius <= cutoff) k += 1;
    int lim = bucket_ends.data[(is_ee ? 16 : 0) + k];
    return (lim < total) ? lim : total;
#else
    return total;
#endif
""")
def _dat_bucket_limit(stats: wp.array[wp.int32], bucket_ends: wp.array[wp.int32],
                      bucket_radius: wp.float32, is_ee: wp.int32, total: wp.int32) -> wp.int32: ...


@wp.func_native(r"""
#if defined(__CUDA_ARCH__)
    auto f_to_ord = [](float f) {
        int bits = __float_as_int(f);
        return (bits >= 0) ? bits : (bits ^ 0x7FFFFFFF);
    };
    float d2 = 0.0f, s2 = 0.0f, sc = 1.0f;
    float lx = INFINITY, ly = INFINITY, lz = INFINITY;
    float hx = -INFINITY, hy = -INFINITY, hz = -INFINITY;
    if (i < n) {
        wp::vec3 p = origin.data[i];
        wp::vec3 ref = reference.data[i];
        wp::vec3 d(prop[0] - p[0], prop[1] - p[1], prop[2] - p[2]);
        displacement.data[i] = d;
        fractions.data[i] = 1.0f;

        s2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        float rx = p[0] - ref[0], ry = p[1] - ref[1], rz = p[2] - ref[2];
        d2 = rx * rx + ry * ry + rz * rz;
        lx = hx = rx; ly = hy = ry; lz = hz = rz;
        sc = fmaxf(1.0f, fmaxf(fabsf(p[0]), fmaxf(fabsf(p[1]), fabsf(p[2]))));
        float motion = sqrtf(s2);
        float eps = fmaxf(1.0e-6f, 4.0f * 1.1920929e-7f * sc);
        float pad = (motion + 24.0f * eps) * (1.0f / 0.94f) + 1.0e-5f * sc;

        uint16_t b_lx, b_hx, b_ly, b_hy, b_lz, b_hz;
        asm("cvt.rm.f16.f32 %0, %1;" : "=h"(b_lx) : "f"(p[0] - pad));
        asm("cvt.rm.f16.f32 %0, %1;" : "=h"(b_hx) : "f"(-(p[0] + pad)));
        asm("cvt.rm.f16.f32 %0, %1;" : "=h"(b_ly) : "f"(p[1] - pad));
        asm("cvt.rm.f16.f32 %0, %1;" : "=h"(b_hy) : "f"(-(p[1] + pad)));
        asm("cvt.rm.f16.f32 %0, %1;" : "=h"(b_lz) : "f"(p[2] - pad));
        asm("cvt.rm.f16.f32 %0, %1;" : "=h"(b_hz) : "f"(-(p[2] + pad)));
        uint32_t px = (uint32_t)b_lx | ((uint32_t)b_hx << 16u);
        uint32_t py = (uint32_t)b_ly | ((uint32_t)b_hy << 16u);
        uint32_t pz = (uint32_t)b_lz | ((uint32_t)b_hz << 16u);
        vert_boxes.data[i] = wp::vec4i((int32_t)px, (int32_t)py, (int32_t)pz, __float_as_int(motion));

        if (!isfinite(d2)) { d2 = INFINITY; lx = ly = lz = -INFINITY; hx = hy = hz = INFINITY; }
        if (!isfinite(s2)) s2 = INFINITY;
        if (!isfinite(sc)) sc = INFINITY;
        if (i == 0) {
            refresh.data[0] = 0;
            if (refresh.shape[0] > 1) refresh.data[1] = 0;
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        d2 = fmaxf(d2, __shfl_xor_sync(0xFFFFFFFFu, d2, offset));
        s2 = fmaxf(s2, __shfl_xor_sync(0xFFFFFFFFu, s2, offset));
        sc = fmaxf(sc, __shfl_xor_sync(0xFFFFFFFFu, sc, offset));
        lx = fminf(lx, __shfl_xor_sync(0xFFFFFFFFu, lx, offset));
        ly = fminf(ly, __shfl_xor_sync(0xFFFFFFFFu, ly, offset));
        lz = fminf(lz, __shfl_xor_sync(0xFFFFFFFFu, lz, offset));
        hx = fmaxf(hx, __shfl_xor_sync(0xFFFFFFFFu, hx, offset));
        hy = fmaxf(hy, __shfl_xor_sync(0xFFFFFFFFu, hy, offset));
        hz = fmaxf(hz, __shfl_xor_sync(0xFFFFFFFFu, hz, offset));
    }
    if ((threadIdx.x & 31) == 0) {
        if (d2 > 0.0f) atomicMax(stats.data + 0, __float_as_int(d2));
        if (s2 > 0.0f) atomicMax(stats.data + 1, __float_as_int(s2));
        atomicMax(stats.data + 2, __float_as_int(sc));
        if (isfinite(lx)) {
            atomicMin(stats.data + 3, f_to_ord(lx));
            atomicMin(stats.data + 4, f_to_ord(ly));
            atomicMin(stats.data + 5, f_to_ord(lz));
            atomicMax(stats.data + 6, f_to_ord(hx));
            atomicMax(stats.data + 7, f_to_ord(hy));
            atomicMax(stats.data + 8, f_to_ord(hz));
        }
    }
#else
    if (i < n) {
        wp::vec3 p = origin.data[i];
        wp::vec3 d = prop - p;
        displacement.data[i] = d;
        fractions.data[i] = 1.0f;
        union { float f; int32_t ii; } u;
        u.f = wp::length(d);
        vert_boxes.data[i] = wp::vec4i(0, 0, 0, u.ii);
        if (i == 0) {
            refresh.data[0] = 0;
            if (refresh.shape[0] > 1) refresh.data[1] = 0;
            stats.data[1] = 1;
        }
    }
#endif
""")
def _init_projection_impl(
    i: wp.int32, n: wp.int32,
    reference: wp.array[wp.vec3], prop: wp.vec3, origin: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3], vert_boxes: wp.array[wp.vec4i],
    fractions: wp.array[float], refresh: wp.array[wp.int32], stats: wp.array[wp.int32],
): ...


@wp.func_native(r"""
#if defined(__CUDA_ARCH__)
    int total = ids_a.shape[0];
    if (pair_counts.shape[0] > 0) total = pair_counts.data[is_ee ? 1 : 0];
    int s2_bits = stats.data[1];
    if (s2_bits == 0) return;
    int count = total;
    if (bucket_ends.shape[0] >= 32 && bucket_radius > 0.0f) {
        float d2 = __int_as_float(stats.data[0]);
        float s2 = __int_as_float(s2_bits);
        float sc = __int_as_float(stats.data[2]);
        if (isfinite(d2) && isfinite(s2) && isfinite(sc)) {
            auto ord_to_f = [](int o) { return __int_as_float((o >= 0) ? o : (o ^ 0x7FFFFFFF)); };
            float wx = ord_to_f(stats.data[6]) - ord_to_f(stats.data[3]);
            float wy = ord_to_f(stats.data[7]) - ord_to_f(stats.data[4]);
            float wz = ord_to_f(stats.data[8]) - ord_to_f(stats.data[5]);
            float w_rel = sqrtf(fmaxf(0.0f, wx * wx + wy * wy + wz * wz));
            float d_bound = 2.0f * sqrtf(d2);
            if (isfinite(w_rel) && w_rel < d_bound) d_bound = w_rel;
            float s_max = sqrtf(s2);
            float eps = fmaxf(1.0e-6f, 4.0f * 1.1920929e-7f * sc);
            float cutoff = (d_bound + 2.0f * s_max) * 1.001f + 68.0f * eps + 1.0e-5f * sc;
            static const float fracs[16] = {
                0.0f, 0.10f, 0.15f, 0.20f, 0.25f, 0.30f, 0.36f, 0.42f,
                0.48f, 0.54f, 0.60f, 0.66f, 0.72f, 0.78f, 0.85f, 0.92f
            };
            int k = 0;
            if (fracs[k + 8] * bucket_radius <= cutoff) k += 8;
            if (fracs[k + 4] * bucket_radius <= cutoff) k += 4;
            if (fracs[k + 2] * bucket_radius <= cutoff) k += 2;
            if (fracs[k + 1] * bucket_radius <= cutoff) k += 1;
            int lim = bucket_ends.data[(is_ee ? 16 : 0) + k];
            if (lim < count) count = lim;
        }
    }
    const int lane = threadIdx.x & 31;
    const int4* ba_ptr = (const int4*)boxes_a.data;
    const int4* bb_ptr = (const int4*)boxes_b.data;
    const int surv_cap = surv.shape[0];
    const int cnt_slot = is_ee ? 10 : 9;
    const int ovf_bit = is_ee ? 2 : 1;
    for (int base = blockIdx.x * 256; base < count; base += stride) {
        int pair = base + threadIdx.x;
        bool ok = false;
        if (pair < count) {
            int ia = __ldg(ids_a.data + pair);
            int ib = __ldg(ids_b.data + pair);
            int4 b0 = __ldg(ba_ptr + ia);
            int4 b1 = __ldg(bb_ptr + ib);
            if (((b0.w | b1.w) & 0x7FFFFFFF) != 0) {
                uint32_t a0 = (uint32_t)b0.x;
                uint32_t c0 = __byte_perm((uint32_t)b1.x, 0u, 0x1032u) ^ 0x80008000u;
                uint32_t a1 = (uint32_t)b0.y;
                uint32_t c1 = __byte_perm((uint32_t)b1.y, 0u, 0x1032u) ^ 0x80008000u;
                uint32_t a2 = (uint32_t)b0.z;
                uint32_t c2 = __byte_perm((uint32_t)b1.z, 0u, 0x1032u) ^ 0x80008000u;
                uint32_t r0, r1, r2;
                asm("set.gt.f16x2.f16x2 %0, %1, %2;" : "=r"(r0) : "r"(a0), "r"(c0));
                asm("set.gt.f16x2.f16x2 %0, %1, %2;" : "=r"(r1) : "r"(a1), "r"(c1));
                asm("set.gt.f16x2.f16x2 %0, %1, %2;" : "=r"(r2) : "r"(a2), "r"(c2));
                ok = ((r0 | r1 | r2) == 0u);
            }
        }
        unsigned mask = __ballot_sync(0xFFFFFFFFu, ok);
        if (mask) {
            int n_hits = __popc(mask);
            int r = __popc(mask & ((1u << lane) - 1u));
            int slot_base = 0;
            if (lane == 0) slot_base = atomicAdd(stats.data + cnt_slot, n_hits);
            slot_base = __shfl_sync(0xFFFFFFFFu, slot_base, 0);
            if (ok) {
                int pos = slot_base + r;
                if (pos < surv_cap) surv.data[pos] = pair;
                else atomicOr(stats.data + 11, ovf_bit);
            }
        }
    }
#else
    if (gid == 0) stats.data[11] |= (is_ee ? 2 : 1);
#endif
""")
def _pair_filter_impl(
    gid: wp.int32, boxes_a: wp.array[wp.vec4i], boxes_b: wp.array[wp.vec4i],
    ids_a: wp.array[wp.int32], ids_b: wp.array[wp.int32],
    pair_counts: wp.array[wp.int32], stats: wp.array[wp.int32],
    bucket_ends: wp.array[wp.int32], bucket_radius: wp.float32,
    is_ee: wp.int32, stride: wp.int32, surv: wp.array[wp.int32],
): ...


@wp.func
def _expand_box(lo: wp.vec3, hi: wp.vec3, motion: float):
    scale = wp.max(1.0, wp.max(wp.max(wp.abs(lo)), wp.max(wp.abs(hi))))
    extent = wp.max(hi - lo)
    pad = (motion + 24.0 * separation_eps(scale) + 0.01 * extent) * _MARGIN_SCALE + 1.0e-5 * scale
    p = wp.vec3(pad, pad, pad)
    return lo - p, hi + p


@wp.func
def _clip_vertex(vertex: int, pos: wp.vec3, delta: wp.vec3, normal: wp.vec3, plane: wp.vec3,
                 gamma: float, eps: float, fractions: wp.array[float]):
    t = plane_truncation_t(pos, delta, normal, plane, gamma, eps)
    if t < 1.0:
        wp.atomic_min(fractions, vertex, t)


@wp.func
def _goal(vertex: int, origin: wp.array[wp.vec3], proposed: wp.array[wp.vec3], relative: int,
          best: wp.array[wp.vec3], orders: wp.array[int]):
    if relative != 0:
        if orders.shape[0] != 0 and orders[1] != 0:  # the guard goes back (solver/guard.py)
            return best[vertex]
        return origin[vertex] + proposed[vertex]
    return proposed[vertex]


@wp.func
def _moved_sq(vertex: int, origin: wp.array[wp.vec3], proposed: wp.array[wp.vec3], relative: int,
              best: wp.array[wp.vec3], orders: wp.array[int]):
    return wp.length_sq(_goal(vertex, origin, proposed, relative, best, orders) - origin[vertex])


@wp.func
def _prim_bounds(
    idx: int, origin: wp.array[wp.vec3], proposed: wp.array[wp.vec3], relative: int,
    best: wp.array[wp.vec3], orders: wp.array[int],
    faces: wp.array2d[wp.int32], edges: wp.array2d[wp.int32],
    face_boxes: wp.array[wp.vec4i], edge_boxes: wp.array[wp.vec4i],
):
    if idx < face_boxes.shape[0]:
        a, b, c = faces[idx, 0], faces[idx, 1], faces[idx, 2]
        pa, pb, pc = origin[a], origin[b], origin[c]
        lo = wp.min(pa, wp.min(pb, pc))
        hi = wp.max(pa, wp.max(pb, pc))
        motion = wp.sqrt(wp.max(_moved_sq(a, origin, proposed, relative, best, orders),
                                wp.max(_moved_sq(b, origin, proposed, relative, best, orders),
                                       _moved_sq(c, origin, proposed, relative, best, orders))))
        blo, bhi = _expand_box(lo, hi, motion)
        face_boxes[idx] = _pack_aabb_fp16(blo, bhi, motion)
    if idx < edge_boxes.shape[0]:
        ea, eb = edges[idx, 0], edges[idx, 1]
        epa, epb = origin[ea], origin[eb]
        lo = wp.min(epa, epb)
        hi = wp.max(epa, epb)
        motion = wp.sqrt(wp.max(_moved_sq(ea, origin, proposed, relative, best, orders),
                                _moved_sq(eb, origin, proposed, relative, best, orders)))
        blo, bhi = _expand_box(lo, hi, motion)
        edge_boxes[idx] = _pack_aabb_fp16(blo, bhi, motion)


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def _pair_filter(vert_boxes: wp.array[wp.vec4i], face_boxes: wp.array[wp.vec4i], edge_boxes: wp.array[wp.vec4i],
                 vertex_ids: wp.array[wp.int32], face_ids: wp.array[wp.int32],
                 edge_a: wp.array[wp.int32], edge_b: wp.array[wp.int32],
                 pair_counts: wp.array[int], stats: wp.array[wp.int32],
                 bucket_ends: wp.array[wp.int32], bucket_radius: float, stride: int,
                 surv_vt: wp.array[wp.int32], surv_ee: wp.array[wp.int32]):
    """List the pairs whose boxes meet: first vertex and triangle, then edge and edge."""
    tid = wp.tid()
    _pair_filter_impl(tid, vert_boxes, face_boxes, vertex_ids, face_ids, pair_counts, stats,
                      bucket_ends, bucket_radius, 0, stride, surv_vt)
    _pair_filter_impl(tid, edge_boxes, edge_boxes, edge_a, edge_b, pair_counts, stats,
                      bucket_ends, bucket_radius, 1, stride, surv_ee)


@wp.func
def _clip_vt_pair(pair: int, origin: wp.array[wp.vec3], displacement: wp.array[wp.vec3],
                  faces: wp.array2d[wp.int32], vertex_ids: wp.array[wp.int32], face_ids: wp.array[wp.int32],
                  gamma: float, fractions: wp.array[float]):
    v = int(vertex_ids[pair])
    f = int(face_ids[pair])
    t0, t1, t2 = faces[f, 0], faces[f, 1], faces[f, 2]
    dv, dt0, dt1, dt2 = displacement[v], displacement[t0], displacement[t1], displacement[t2]
    pv, p0, p1, p2 = origin[v], origin[t0], origin[t1], origin[t2]
    valid, normal, plane, eps = vt_division_plane(pv, dv, p0, dt0, p1, dt1, p2, dt2)
    if valid:
        _clip_vertex(v, pv, dv, normal, plane, gamma, eps, fractions)
        _clip_vertex(t0, p0, dt0, -normal, plane, gamma, eps, fractions)
        _clip_vertex(t1, p1, dt1, -normal, plane, gamma, eps, fractions)
        _clip_vertex(t2, p2, dt2, -normal, plane, gamma, eps, fractions)


@wp.func
def _clip_ee_pair(pair: int, origin: wp.array[wp.vec3], displacement: wp.array[wp.vec3],
                  edges: wp.array2d[wp.int32], edge_a: wp.array[wp.int32], edge_b: wp.array[wp.int32],
                  gamma: float, fractions: wp.array[float]):
    ea = int(edge_a[pair])
    eb = int(edge_b[pair])
    a0, a1 = edges[ea, 0], edges[ea, 1]
    b0, b1 = edges[eb, 0], edges[eb, 1]
    da0, da1, db0, db1 = displacement[a0], displacement[a1], displacement[b0], displacement[b1]
    pa0, pa1, pb0, pb1 = origin[a0], origin[a1], origin[b0], origin[b1]
    valid, normal, plane, eps = ee_division_plane(pa0, da0, pa1, da1, pb0, db0, pb1, db1)
    if valid:
        _clip_vertex(a0, pa0, da0, normal, plane, gamma, eps, fractions)
        _clip_vertex(a1, pa1, da1, normal, plane, gamma, eps, fractions)
        _clip_vertex(b0, pb0, db0, -normal, plane, gamma, eps, fractions)
        _clip_vertex(b1, pb1, db1, -normal, plane, gamma, eps, fractions)


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def _vt_truncate(origin: wp.array[wp.vec3], displacement: wp.array[wp.vec3],
                 vert_boxes: wp.array[wp.vec4i], face_boxes: wp.array[wp.vec4i],
                 faces: wp.array2d[wp.int32], vertex_ids: wp.array[wp.int32], face_ids: wp.array[wp.int32],
                 pair_counts: wp.array[int], stats: wp.array[wp.int32],
                 bucket_ends: wp.array[wp.int32], bucket_radius: float,
                 surv: wp.array[wp.int32], stride: int, gamma: float, fractions: wp.array[float]):
    tid = wp.tid()
    if (stats[11] & 1) == 0:
        n_surv = stats[9]
        if tid >= n_surv:
            return
        for k in range(tid, n_surv, stride):
            _clip_vt_pair(int(surv[k]), origin, displacement, faces, vertex_ids, face_ids, gamma, fractions)
        return
    count = vertex_ids.shape[0]
    if pair_counts.shape[0] > 0:
        count = int(pair_counts[0])
    count = _dat_bucket_limit(stats, bucket_ends, bucket_radius, 0, count)
    if tid >= count:
        return
    for pair in range(tid, count, stride):
        v = int(vertex_ids[pair])
        f = int(face_ids[pair])
        if _boxes_separated_or_static(vert_boxes[v], face_boxes[f]) == 0:
            _clip_vt_pair(pair, origin, displacement, faces, vertex_ids, face_ids, gamma, fractions)


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def _ee_truncate(origin: wp.array[wp.vec3], displacement: wp.array[wp.vec3],
                 edge_boxes: wp.array[wp.vec4i],
                 edges: wp.array2d[wp.int32], edge_a: wp.array[wp.int32], edge_b: wp.array[wp.int32],
                 pair_counts: wp.array[int], stats: wp.array[wp.int32],
                 bucket_ends: wp.array[wp.int32], bucket_radius: float,
                 surv: wp.array[wp.int32], stride: int, gamma: float, fractions: wp.array[float]):
    tid = wp.tid()
    if (stats[11] & 2) == 0:
        n_surv = stats[10]
        if tid >= n_surv:
            return
        for k in range(tid, n_surv, stride):
            _clip_ee_pair(int(surv[k]), origin, displacement, edges, edge_a, edge_b, gamma, fractions)
        return
    count = edge_a.shape[0]
    if pair_counts.shape[0] > 0:
        count = int(pair_counts[1])
    count = _dat_bucket_limit(stats, bucket_ends, bucket_radius, 1, count)
    if tid >= count:
        return
    for pair in range(tid, count, stride):
        ea = int(edge_a[pair])
        eb = int(edge_b[pair])
        if _boxes_separated_or_static(edge_boxes[ea], edge_boxes[eb]) == 0:
            _clip_ee_pair(pair, origin, displacement, edges, edge_a, edge_b, gamma, fractions)


@wp.kernel(module="unique", module_options={"fuse_fp": False, "enable_backward": False})
def _apply_truncation(
    reference: wp.array[wp.vec3], current: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3], fractions: wp.array[float], radius: float,
    positions: wp.array[wp.vec3],
    refresh_radius: float, moved_start: int, refresh: wp.array[wp.int32],
    stats: wp.array[wp.int32],
):
    i = wp.tid()
    if i == 0:
        stats[0] = 0
        stats[1] = 0
        stats[2] = 0
        stats[3] = _ORD_POS_INF
        stats[4] = _ORD_POS_INF
        stats[5] = _ORD_POS_INF
        stats[6] = _ORD_NEG_INF
        stats[7] = _ORD_NEG_INF
        stats[8] = _ORD_NEG_INF
        stats[9] = 0
        stats[10] = 0
        stats[11] = 0
    point = current[i]
    direction = displacement[i] * fractions[i]
    offset = point - reference[i]
    a = wp.dot(direction, direction)
    b = 2.0 * wp.dot(offset, direction)
    c = wp.dot(offset, offset) - radius * radius
    budget = float(1.0)
    if wp.length(offset + direction) > radius and a > 0.0:
        disc = wp.sqrt(wp.max(b * b - 4.0 * a * c, 0.0))
        # Avoid cancellation for small outward steps.
        root = float(0.0)
        if b >= 0.0:
            root = -2.0 * c / wp.max(b + disc, 1.0e-30)
        else:
            root = (-b + disc) / wp.max(2.0 * a, 1.0e-30)
        budget = wp.clamp(root, 0.0, 1.0)
    pos = point + direction * budget
    positions[i] = pos
    if budget < 1.0 or wp.length(pos - reference[i]) >= refresh_radius:
        wp.atomic_max(refresh, 0, 1)
    if moved_start >= 0 and i >= moved_start:
        if pos[0] != point[0] or pos[1] != point[1] or pos[2] != point[2]:
            wp.atomic_max(refresh, 1, 1)


@wp.kernel(grid_stride=False, module="unique", module_options={"fuse_fp": False, "enable_backward": False})
def _init_projection(reference: wp.array[wp.vec3], proposed: wp.array[wp.vec3], origin: wp.array[wp.vec3],
                     displacement: wp.array[wp.vec3], vert_boxes: wp.array[wp.vec4i],
                     fractions: wp.array[float], refresh: wp.array[wp.int32], stats: wp.array[wp.int32], n: int,
                     faces: wp.array2d[wp.int32], edges: wp.array2d[wp.int32],
                     face_boxes: wp.array[wp.vec4i], edge_boxes: wp.array[wp.vec4i], relative: int,
                     best: wp.array[wp.vec3], orders: wp.array[int]):
    """How far each vertex wants to move, and boxes around where each vertex, face and edge may go."""
    idx = wp.tid()
    if idx < ((n + 255) // 256) * 256:  # whole warps, which find the largest motion together
        goal = wp.vec3(0.0)
        if idx < n:
            goal = _goal(idx, origin, proposed, relative, best, orders)
        _init_projection_impl(idx, n, reference, goal, origin, displacement, vert_boxes, fractions, refresh, stats)
    _prim_bounds(idx, origin, proposed, relative, best, orders, faces, edges, face_boxes, edge_boxes)


class DAT:
    """Divide and Truncate (DAT) to guarantee intersection-free vertex updates."""

    def __init__(self, model, *, query_radius=0.02, gamma=0.85):
        wp.init()
        sm_count = wp.get_device(str(model.rest.device)).sm_count
        threads = pair_threads(sm_count, len(model.rest))
        self.launcher = KernelLauncher(max_blocks=threads // 256)
        self._clip_max_threads = min(sm_count * 4 * 256, threads)
        self.query_radius = query_radius
        self.gamma = gamma
        self._empty_counts = model.rest.new_empty(0, dtype=torch.int32)
        self._faces_i32 = model.faces.to(torch.int32).contiguous()
        self._edges_i32 = model.edges.to(torch.int32).contiguous()
        self._empty_counts_wp = from_torch(self._empty_counts)
        self._empty_best = model.rest.new_empty((0, 3))
        self._empty_best_wp = from_torch(self._empty_best, dtype=wp.vec3)
        self._faces_wp = from_torch(self._faces_i32)
        self._edges_wp = from_torch(self._edges_i32)

        num_verts = len(model.rest)
        dev = model.rest.device
        self._displacement = model.rest.new_empty((num_verts, 3))
        self._vert_boxes = torch.empty((num_verts, 4), dtype=torch.int32, device=dev)
        self._fractions = model.rest.new_empty(num_verts)
        self._face_boxes = torch.empty((len(self._faces_i32), 4), dtype=torch.int32, device=dev)
        self._edge_boxes = torch.empty((len(self._edges_i32), 4), dtype=torch.int32, device=dev)
        self._empty_boxes = torch.empty((0, 4), dtype=torch.int32, device=dev)
        self._stats = torch.tensor(
            [0, 0, 0, 0x7F800000, 0x7F800000, 0x7F800000, -0x7F800001, -0x7F800001, -0x7F800001, 0, 0, 0],
            dtype=torch.int32, device=dev,
        )
        self._surv_vt = torch.empty(_SURV_CAP, dtype=torch.int32, device=dev)
        self._surv_ee = torch.empty(_SURV_CAP, dtype=torch.int32, device=dev)
        self._disp_wp = from_torch(self._displacement, dtype=wp.vec3)
        self._vert_boxes_wp = from_torch(self._vert_boxes, dtype=wp.vec4i)
        self._fractions_wp = from_torch(self._fractions)
        self._face_boxes_wp = from_torch(self._face_boxes, dtype=wp.vec4i)
        self._edge_boxes_wp = from_torch(self._edge_boxes, dtype=wp.vec4i)
        self._empty_boxes_wp = from_torch(self._empty_boxes, dtype=wp.vec4i)
        self._stats_wp = from_torch(self._stats)
        self._surv_vt_wp = from_torch(self._surv_vt)
        self._surv_ee_wp = from_torch(self._surv_ee)

    @torch.no_grad()
    def load(self, model):
        """Take the faces and edges of another model of the same sizes. Captured graphs follow."""
        self._faces_i32.copy_(model.faces)
        self._edges_i32.copy_(model.edges)

    @property
    def radius(self):
        return self.gamma * self.query_radius * 0.5

    @torch.no_grad()
    def project(self, snapshot: ContactSnapshot, proposed: torch.Tensor, current: torch.Tensor,
                *, pair_counts=None, track_moved_from: int = -1, relative: bool = False, guard=None, bodies=None, lines=None,
                positions_out: torch.Tensor | None = None,
                refresh_out: torch.Tensor | None = None) -> Projection:
        """The positions closest to `proposed` on the straight way from `current` that keep every pair
        apart. relative: `proposed` holds moves, not positions, and the guard may go back instead."""
        positions = (torch.empty_like(current, memory_format=torch.contiguous_format)
                     if positions_out is None else positions_out)
        refresh_len = 2 if track_moved_from >= 0 else 1
        refresh = (torch.empty(refresh_len, device=current.device, dtype=torch.int32)
                   if refresh_out is None else refresh_out)

        origin_arg = (current, wp.vec3)
        ref_arg = (snapshot.reference, wp.vec3)
        counts_arg = self._empty_counts_wp if pair_counts is None else pair_counts

        pairs = snapshot.contacts
        vt_n = pairs.vertex_ids.numel()
        ee_n = pairs.edge_a.numel()
        b_ends = self._empty_counts_wp if pairs.bucket_ends is None else pairs.bucket_ends
        b_rad = float(pairs.bucket_radius) if pairs.bucket_ends is not None else 0.0
        n_verts = len(current)
        nf = len(self._faces_i32) if vt_n else 0
        ne = len(self._edges_i32) if ee_n else 0
        fb_wp = self._face_boxes_wp if vt_n else self._empty_boxes_wp
        eb_wp = self._edge_boxes_wp if ee_n else self._empty_boxes_wp
        blocks = lambda count: ((count + 255) // 256) * 256

        with wp.ScopedStream(warp_stream(current.device), sync_enter=False, sync_exit=False):
            self.launcher.launch(_init_projection, blocks(max(n_verts, nf, ne)), [
                ref_arg, (proposed, wp.vec3), origin_arg, self._disp_wp,
                self._vert_boxes_wp, self._fractions_wp, refresh, self._stats_wp, n_verts,
                self._faces_wp, self._edges_wp, fb_wp, eb_wp, int(relative),
                self._empty_best_wp if guard is None else guard.best_wp,
                self._empty_counts_wp if guard is None else guard.orders_wp])
            if vt_n or ee_n:
                stride = min(blocks(max(vt_n, ee_n)), self.launcher.max_blocks * 256)
                self.launcher.launch(_pair_filter, stride, inputs=[
                    self._vert_boxes_wp, fb_wp, eb_wp, pairs.vertex_ids, pairs.face_ids, pairs.edge_a, pairs.edge_b,
                    counts_arg, self._stats_wp, b_ends, b_rad, stride, self._surv_vt_wp, self._surv_ee_wp])
                # Two launches: in one kernel the compiler joins other multiplications and additions
                # here, and the last digits change.
                if vt_n:
                    stride = min(vt_n, self._clip_max_threads)
                    self.launcher.launch(_vt_truncate, stride, inputs=[
                        origin_arg, self._disp_wp, self._vert_boxes_wp, fb_wp, self._faces_wp,
                        pairs.vertex_ids, pairs.face_ids, counts_arg, self._stats_wp,
                        b_ends, b_rad, self._surv_vt_wp, stride, self.gamma, self._fractions_wp])
                if ee_n:
                    stride = min(ee_n, self._clip_max_threads)
                    self.launcher.launch(_ee_truncate, stride, inputs=[
                        origin_arg, self._disp_wp, eb_wp, self._edges_wp,
                        pairs.edge_a, pairs.edge_b, counts_arg, self._stats_wp,
                        b_ends, b_rad, self._surv_ee_wp, stride, self.gamma, self._fractions_wp])
            self.launcher.launch(_apply_truncation, n_verts, [
                ref_arg, origin_arg, self._disp_wp, self._fractions_wp,
                self.radius, (positions, wp.vec3), self.radius * (1 - 1e-6),
                track_moved_from, refresh, self._stats_wp])
        if bodies is not None:  # a rigid body's points go the same share of their way (solver/rigid.py)
            bodies.follow(self, snapshot.reference, current, positions)
        if lines is not None:  # and so do those of a line (solver/lines.py)
            lines.follow(self, snapshot.reference, current, positions, bodies)
        return Projection(positions, refresh)
