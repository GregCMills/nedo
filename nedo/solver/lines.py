"""Lines, such as ropes and threads, each solved as a whole in every iteration.

A stiff rope hands a pull on over its whole length at once. Neither the network nor the sweeps of linear.py get that far
in one time step. But a line's points only answer to the two before and the two behind, so its matrix is a narrow band,
and one pass along the line and one back solve it exactly. Each iteration makes one such Newton step for every line, all
lines at the same time. What touches a line stays where it is meanwhile. To the network and to linear.py the points of lines
are pinned, like those of rigid bodies.
"""
import torch
import warp as wp

from ..energy.kernels import FrictionTable, _contact_bucket_limit, _ee_cull_and_closest, _vt_cull_and_closest, pair_friction
from ..energy.lines import STIFFEST, UNIT, Shape, beside, pair_reach, pressed, touching
from ..warp_utils import from_torch, warp_stream
from .linear import Touch, note
from .rigid import Bodies, allowed, set_goal

wp.set_module_options({"enable_backward": False})
_GRAVITY = wp.constant(9.81)
_SOLVED = wp.constant(3)  # in the guard's orders
# A segment is 1e4 to 1e5 times as stiff as the inertia of its points. In float32 the solved steps often led uphill, and a heap of cord
# never came to rest.
real = wp.float64
Block = wp.types.matrix(shape=(3, 3), dtype=real)
Place = wp.types.vector(length=3, dtype=real)


@wp.struct
class Segment:
    """How a segment resists: its own matrix, and what a corner at one of its ends sees of a move."""
    pull: Block
    turn: Block


@wp.func
def segment(s: Shape, x: wp.array[wp.vec3], k: int):
    d = Place(x[s.points[k + 1]] - x[s.points[k]])
    l = wp.max(wp.length(d), real(1.0e-9))
    t = d / l
    out, along = Segment(), wp.outer(t, t)
    off = wp.identity(3, dtype=real) - along
    k_all = real(s.stretch[k]) / real(s.length[k])
    # Pressed together it gives way sideways. That counts as if it resisted as much, or a slack cord jumps to far off.
    out.pull = k_all * along + k_all * wp.abs(real(1.0) - real(s.length[k]) / l) * off
    out.turn = off / l
    return out


@wp.func
def add_block(sums: wp.array2d[wp.int64], k: int, m: wp.mat33):
    for i in range(3):
        for j in range(3):
            wp.atomic_add(sums, k, 3 * i + j, wp.int64(wp.rint(wp.clamp(m[i, j], -STIFFEST, STIFFEST) * UNIT)))


@wp.func
def take_block(sums: wp.array2d[wp.int64], k: int):
    m = wp.mat33()
    for i in range(3):
        for j in range(3):
            m[i, j] = float(sums[k, 3 * i + j]) / UNIT
            sums[k, 3 * i + j] = wp.int64(0)
    return m


@wp.func
def resist(s: Shape, ids: wp.vec4i, w: wp.vec4, two: bool, apart: wp.vec3, x: wp.array[wp.vec3], start: wp.array[wp.vec3], radius: float,
           soft: float, friction: float, epsilon: float, own: wp.array2d[wp.int64], one: wp.array2d[wp.int64]):
    a, b = s.at[ids[0]], s.at[ids[2]]
    d = wp.length(apart)
    m = wp.mat33()
    reach = pair_reach(s, ids, w, two, radius)
    if d < reach:
        m += touching(s, ids, w, apart, reach, x, start, soft, friction, epsilon).resist
    if d < radius:  # the contact that all surfaces have
        slip = wp.vec3(0.0)
        for k in range(4):
            slip += w[k] * (x[ids[k]] - start[ids[k]])
        m += pressed(apart, slip, radius, soft, friction, epsilon).resist
    if a >= 0 and b >= 0:  # both give way, and neither knows of the other
        m = 2.0 * m
    for side in range(2):
        k = a
        if side == 1:
            k = b
        if k >= 0:
            u = w[2 * side]
            add_block(own, k, u * u * m)
            if two:
                v = w[2 * side + 1]
                other = s.at[ids[2 * side + 1]]
                add_block(own, other, v * v * m)
                add_block(one, wp.max(k, other), u * v * m)


@wp.kernel(module="unique")
def _contacts(s: Shape, x: wp.array[wp.vec3], start: wp.array[wp.vec3], faces: wp.array2d[wp.int32], edges: wp.array2d[wp.int32],
              vertices: wp.array[wp.int32], face_ids: wp.array[wp.int32], edge_a: wp.array[wp.int32], edge_b: wp.array[wp.int32],
              radius: float, widest: float, stiffness: float, friction: float, table: FrictionTable, epsilon: float, edge_epsilon: float,
              counts: wp.array[int], drift: wp.array[wp.int32], bucket_ends: wp.array[wp.int32], bucket_radius: float, stride: int,
              own: wp.array2d[wp.int64], one: wp.array2d[wp.int64]):
    """How what touches a line holds it. The forces are in the gradient (energy/lines.py)."""
    tid = wp.tid()
    count = _contact_bucket_limit(drift, bucket_ends, bucket_radius, widest, 0, int(counts[0]))
    for p in range(tid, count, stride):
        v, f = int(vertices[p]), int(face_ids[p])
        if s.at[v] >= 0:
            ids = wp.vec4i(v, faces[f, 0], faces[f, 1], faces[f, 2])
            hit, apart, bary = _vt_cull_and_closest(x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], widest)
            if hit:
                resist(s, ids, wp.vec4(1.0, -bary[0], -bary[1], -bary[2]), False, apart, x, start, radius, stiffness,
                       pair_friction(friction, table, ids), epsilon, own, one)
    count = _contact_bucket_limit(drift, bucket_ends, bucket_radius, widest, 1, int(counts[1]))
    for p in range(tid, count, stride):
        e, f = int(edge_a[p]), int(edge_b[p])
        if s.at[edges[e, 0]] >= 0 or s.at[edges[f, 0]] >= 0:
            ids = wp.vec4i(edges[e, 0], edges[e, 1], edges[f, 0], edges[f, 1])
            hit, apart, st = _ee_cull_and_closest(x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], widest, edge_epsilon)
            if hit:
                resist(s, ids, wp.vec4(1.0 - st[0], st[0], st[1] - 1.0, -st[1]), True, apart, x, start, radius, stiffness,
                       pair_friction(friction, table, ids), epsilon, own, one)


@wp.func
def note_soft(s: Shape, ids: wp.vec4i, w: wp.vec4, two: bool, apart: wp.vec3, x: wp.array[wp.vec3], start: wp.array[wp.vec3], radius: float,
              soft: float, friction: float, epsilon: float, touch: Touch):
    if s.at[ids[0]] >= 0 and s.at[ids[2]] >= 0:
        return
    reach = pair_reach(s, ids, w, two, radius)
    if wp.length(apart) < reach:
        note(touch, ids, w, touching(s, ids, w, apart, reach, x, start, soft, friction, epsilon).resist)


@wp.kernel(module="unique")
def _note(s: Shape, x: wp.array[wp.vec3], start: wp.array[wp.vec3], faces: wp.array2d[wp.int32], edges: wp.array2d[wp.int32],
          vertices: wp.array[wp.int32], face_ids: wp.array[wp.int32], edge_a: wp.array[wp.int32], edge_b: wp.array[wp.int32],
          radius: float, widest: float, stiffness: float, friction: float, table: FrictionTable, epsilon: float, edge_epsilon: float,
          counts: wp.array[int], drift: wp.array[wp.int32], bucket_ends: wp.array[wp.int32], bucket_radius: float, stride: int, touch: Touch):
    """How lines hold the soft things they touch, for the straight step (linear.py)."""
    tid = wp.tid()
    count = _contact_bucket_limit(drift, bucket_ends, bucket_radius, widest, 0, int(counts[0]))
    for p in range(tid, count, stride):
        v, f = int(vertices[p]), int(face_ids[p])
        if s.at[v] >= 0:
            ids = wp.vec4i(v, faces[f, 0], faces[f, 1], faces[f, 2])
            hit, apart, bary = _vt_cull_and_closest(x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], widest)
            if hit:
                note_soft(s, ids, wp.vec4(1.0, -bary[0], -bary[1], -bary[2]), False, apart, x, start, radius, stiffness,
                          pair_friction(friction, table, ids), epsilon, touch)
    count = _contact_bucket_limit(drift, bucket_ends, bucket_radius, widest, 1, int(counts[1]))
    for p in range(tid, count, stride):
        e, f = int(edge_a[p]), int(edge_b[p])
        if s.at[edges[e, 0]] >= 0 or s.at[edges[f, 0]] >= 0:
            ids = wp.vec4i(edges[e, 0], edges[e, 1], edges[f, 0], edges[f, 1])
            hit, apart, st = _ee_cull_and_closest(x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], widest, edge_epsilon)
            if hit:
                note_soft(s, ids, wp.vec4(1.0 - st[0], st[0], st[1] - 1.0, -st[1]), True, apart, x, start, radius, stiffness,
                          pair_friction(friction, table, ids), epsilon, touch)


@wp.kernel(module="unique")
def _rows(s: Shape, first: wp.array[int], mass: wp.array[float], dt: float, x: wp.array[wp.vec3], start: wp.array[wp.vec3],
          points: wp.array2d[wp.vec3], shift: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3], radius: float, stiffness: float,
          friction: float, table: FrictionTable, epsilon: float, own_sums: wp.array2d[wp.int64], one_sums: wp.array2d[wp.int64],
          spring: wp.array[float], own: wp.array[Block], one: wp.array[Block], two: wp.array[Block]):
    """Each point's row of its line's matrix: with itself, with the point before and with the one before that."""
    k = wp.tid()
    i = s.points[k]
    begin, end = first[s.line[k]], first[s.line[k] + 1]
    a = real(mass[i] / (dt * dt) + spring[k]) * wp.identity(3, dtype=real) + Block(take_block(own_sums, k))
    b, c = Block(take_block(one_sums, k)), Block()
    before, after, far = Segment(), Segment(), Segment()
    if k > begin:
        before = segment(s, x, k - 1)
        a += before.pull
        b -= before.pull
    if k + 1 < end:
        after = segment(s, x, k)
        a += after.pull
        if k + 2 < end:
            a += real(s.bend[k]) * (after.turn * after.turn)
        if k > begin:
            both = before.turn + after.turn
            a += real(s.bend[k - 1]) * (both * both)
            b -= real(s.bend[k - 1]) * (both * before.turn)
    if k > begin + 1:
        far = segment(s, x, k - 2)
        a += real(s.bend[k - 2]) * (before.turn * before.turn)
        b -= real(s.bend[k - 2]) * (before.turn * (far.turn + before.turn))
        c = real(s.bend[k - 2]) * (before.turn * far.turn)
    for shape in range(points.shape[1]):
        n = normals[i, shape]
        gap = wp.dot(x[i] - points[i, shape], n)
        if gap < radius + s.thick[i]:
            mu = friction
            if table.pairs.shape[0] > 0:
                mu = table.pairs[table.ids[i], table.obstacles[shape]]
            slip = x[i] - start[i] - shift[i, shape]
            a += Block(beside(s, k, n, gap, radius + s.thick[i], slip, s.firm[k], mu, epsilon).resist)
            if gap < radius:
                a += Block(beside(s, k, n, gap, radius, slip, stiffness, mu, epsilon).resist)
    own[k] = a
    one[k] = b
    two[k] = c


@wp.struct
class Ends:
    """What bodies feel of the lines that are tied to them, line by line. a: a line's first place, b: its last."""
    body: wp.array[wp.vec2i]  # of solver.bodies, the one whose points a and b are, or -1
    aa: wp.array[Block]  # the force on a, if a moves and the line's inside gives way
    ab: wp.array[Block]
    bb: wp.array[Block]
    a: wp.array[Place]  # and if neither moves
    b: wp.array[Place]


@wp.func
def factor_of(b: Bodies, i: int):
    """A body's matrix is u^T u (rigid.py)."""
    u, slot = wp.spatial_matrix(), int(0)
    for k in range(6):
        for m in range(k, 6):
            u[k, m] = b.factor[i, slot]
            slot += 1
    return u


@wp.func
def factored(h: wp.spatial_matrix):
    u = wp.spatial_matrix()
    for k in range(6):
        p = h[k, k]
        for m in range(k):
            p -= u[m, k] * u[m, k]
        u[k, k] = wp.sqrt(wp.max(p, 1.0e-30))
        for m in range(k + 1, 6):
            q = h[k, m]
            for j in range(k):
                q -= u[j, k] * u[j, m]
            u[k, m] = q / u[k, k]
    return u


@wp.func
def solved(u: wp.spatial_matrix, f: wp.spatial_vector):
    x = f + wp.spatial_vector()
    for k in range(6):
        for m in range(k):
            x[k] -= u[m, k] * x[m]
        x[k] = x[k] / u[k, k]
    for back in range(6):
        k = 5 - back
        for m in range(k + 1, 6):
            x[k] -= u[k, m] * x[m]
        x[k] = x[k] / u[k, k]
    return x


@wp.func
def pushes(arm: wp.vec3, f: wp.vec3):
    t = wp.cross(arm, f)
    return wp.spatial_vector(f[0], f[1], f[2], t[0], t[1], t[2])


@wp.func
def goes(arm: wp.vec3, x: wp.spatial_vector):
    """How far a point of a body goes in its step x."""
    return wp.vec3(x[0], x[1], x[2]) + wp.cross(wp.vec3(x[3], x[4], x[5]), arm)


@wp.func
def step_of(b: Bodies, i: int):
    x = wp.spatial_vector()
    for k in range(6):
        x[k] = float(b.step[i, k])
    return x


@wp.func
def arm_of(b: Bodies, i: int, x: wp.vec3):
    return wp.vec3(wp.vec3d(x) - b.c_from[i])


@wp.func
def felt(h: wp.spatial_matrix, arm: wp.vec3, m: wp.mat33, other: wp.vec3):
    """h, and what it takes to move one point of a body if that pulls with m at a point of it that is `arm` from its centre."""
    out = h + wp.spatial_matrix()
    for k in range(6):
        e = wp.spatial_vector()
        e[k] = 1.0
        f = pushes(arm, m * goes(other, e))
        for n in range(6):
            out[n, k] += f[n]
    return out


@wp.func
def firmness(b: Bodies, i: int, arm: wp.vec3):
    """The force that it takes to keep a point of a body from where the body would go, if nothing else changes."""
    u, gives = factor_of(b, i), wp.mat33()
    for m in range(3):
        e = wp.vec3()
        e[m] = 1.0
        d = goes(arm, solved(u, pushes(arm, e)))
        for n in range(3):
            gives[n, m] = d[n]
    scale = 1.0 / wp.trace(gives)
    held = wp.inverse(0.5 * scale * (gives + wp.transpose(gives))) * scale
    return 0.5 * (held + wp.transpose(held))


@wp.kernel
def _reach(first: wp.array[int], tied: wp.array[int], one: wp.array[Block], two: wp.array[Block], own: wp.array[Block],
           inverse: wp.array[Block], near: wp.array[Block], far: wp.array[Block], move: wp.array[Place],
           with_a: wp.array[Block], with_b: wp.array[Block], ends: Ends):
    """How the inside of a line goes along with its ends, and what they then feel."""
    line = tied[wp.tid()]
    a, z = first[line], first[line + 1] - 1
    a1, a2, z1, z2 = Block(), Block(), Block(), Block()  # of the place before and the one before that
    for k in range(a + 1, z):
        ra, rz = Block(), Block()
        if k == a + 1:
            ra = -one[k]
        if k == a + 2:
            ra = -two[k]
        if k == z - 1:
            rz = -wp.transpose(one[z])
        if k == z - 2:
            rz = -wp.transpose(two[z])
        ra = ra - far[k] * a2 - near[k] * a1
        rz = rz - far[k] * z2 - near[k] * z1
        with_a[k] = ra
        with_b[k] = rz
        a2 = a1
        a1 = ra
        z2 = z1
        z1 = rz
    a1 = Block()
    a2 = Block()
    z1 = Block()
    z2 = Block()
    f1, g1, g2 = Block(), Block(), Block()
    for back in range(z - a - 1):
        k = z - 1 - back
        ra = inverse[k] * with_a[k] - wp.transpose(f1) * a1 - wp.transpose(g2) * a2
        rz = inverse[k] * with_b[k] - wp.transpose(f1) * z1 - wp.transpose(g2) * z2
        a2 = a1
        a1 = ra
        z2 = z1
        z1 = rz
        f1 = near[k]
        g2 = g1
        g1 = far[k]
        with_a[k] = ra
        with_b[k] = rz
    aa, ab, bb = own[a] + Block(), Block(), own[z] + Block()
    fa, fb = Place(), Place()
    for n in range(1, 3):
        if a + n < z:
            from_a, from_b = wp.transpose(one[a + 1]), one[z] + Block()
            if n == 2:
                from_a = wp.transpose(two[a + 2])
                from_b = two[z] + Block()
            aa += from_a * with_a[a + n]
            ab += from_a * with_b[a + n]
            bb += from_b * with_b[z - n]
            fa += from_a * move[a + n]
            fb += from_b * move[z - n]
    if a + 2 == z:
        ab += wp.transpose(two[z])
    ends.aa[line] = real(0.5) * (aa + wp.transpose(aa))
    ends.ab[line] = ab
    ends.bb[line] = real(0.5) * (bb + wp.transpose(bb))
    ends.a[line] = fa
    ends.b[line] = fb


@wp.kernel
def _bodies(s: Shape, b: Bodies, first: wp.array[int], tied: wp.array[int], ends: Ends, x: wp.array[wp.vec3], orders: wp.array[int],
            after: wp.array2d[float]):
    """The bodies' steps once more, now that their lines hold them as firmly as they do. A body at a line's other end counts as free
    but for this line: so one line between two bodies is solved exactly, and so is a body on many lines."""
    i = wp.tid()
    if orders[1] != 0:  # the guard goes back
        return
    u = factor_of(b, i)
    h = wp.transpose(u) * u
    f, some = h * step_of(b, i), int(0)
    for n in range(tied.shape[0]):  # in the same order always, or the last digit changes from run to run
        line = tied[n]
        who = ends.body[line]
        if who[0] != i and who[1] != i:
            continue
        some = 1
        a, z = x[s.points[first[line]]], x[s.points[first[line + 1] - 1]]
        aa, ab, bb = wp.mat33(ends.aa[line]), wp.mat33(ends.ab[line]), wp.mat33(ends.bb[line])
        fa, fb = wp.vec3(ends.a[line]), wp.vec3(ends.b[line])
        if who[0] == i and who[1] == i:
            arm, other = arm_of(b, i, a), arm_of(b, i, z)
            h = felt(felt(felt(felt(h, arm, aa, arm), arm, ab, other), other, wp.transpose(ab), arm), other, bb, other)
            f -= pushes(arm, fa) + pushes(other, fb)
            continue
        here, there, rest = a + wp.vec3(), z + wp.vec3(), int(who[1])
        if who[1] == i:
            here = z + wp.vec3()
            there = a + wp.vec3()
            rest = int(who[0])
            swap, force = aa + wp.mat33(), fa + wp.vec3()
            aa = bb + wp.mat33()
            bb = swap + wp.mat33()
            ab = wp.transpose(ab)
            fa = fb + wp.vec3()
            fb = force + wp.vec3()
        if rest >= 0:
            far = arm_of(b, rest, there)
            held = firmness(b, rest, far)
            through = ab * wp.inverse(held + bb)
            aa -= through * wp.transpose(ab)
            fa += through * (held * goes(far, step_of(b, rest)) - fb)
        arm = arm_of(b, i, here)
        h = felt(h, arm, aa, arm)
        f -= pushes(arm, fa)
    if some != 0:
        step = solved(factored(h), f)
        for k in range(6):
            after[i, k] = step[k]
    else:
        for k in range(6):
            after[i, k] = float(b.step[i, k])


@wp.kernel
def _go(b: Bodies, orders: wp.array[int], after: wp.array2d[float]):
    i = wp.tid()
    if orders[1] == 0:
        for k in range(6):
            b.step[i, k] = wp.float64(after[i, k])
        set_goal(b, i)


@wp.kernel
def _along(s: Shape, b: Bodies, first: wp.array[int], ends: Ends, x: wp.array[wp.vec3], with_a: wp.array[Block], with_b: wp.array[Block],
           move: wp.array[Place]):
    """The inside of a tied line goes where its ends then lead it."""
    k = wp.tid()
    line = s.line[k]
    who, a, z = ends.body[line], first[line], first[line + 1] - 1
    if who[0] >= 0:
        go = Place(goes(arm_of(b, who[0], x[s.points[a]]), step_of(b, who[0])))
        if k == a:
            move[k] = go
        elif k < z:
            move[k] = move[k] + with_a[k] * go
    if who[1] >= 0:
        go = Place(goes(arm_of(b, who[1], x[s.points[z]]), step_of(b, who[1])))
        if k == z:
            move[k] = go
        elif k > a:
            move[k] = move[k] + with_b[k] * go


@wp.kernel
def _solve(s: Shape, first: wp.array[int], gradient: wp.array[wp.vec3], body: wp.array[int], dt: float,
           own: wp.array[Block], one: wp.array[Block], two: wp.array[Block],
           inverse: wp.array[Block], near: wp.array[Block], far: wp.array[Block], move: wp.array[Place],
           orders: wp.array[int], tolerance: float):
    """From one end to the other and back: L D L^T of the band. Line i's places begin at first[i]."""
    line = wp.tid()
    begin, end = first[line], first[line + 1]
    # Of the point before and the one before that: the inverse, what is on the right, and the factor to its neighbour.
    d1 = Block()
    d2 = Block()
    r1 = Place()
    r2 = Place()
    f1 = Block()
    for k in range(begin, end):
        d, r, f, g = Block(), Place(), Block(), Block()
        if s.held[k] == 0 and body[k] < 0:
            c = two[k] + Block()
            g = c * d2
            t = one[k] - c * wp.transpose(f1)
            f = t * d1
            d = wp.inverse(own[k] - g * wp.transpose(c) - f * wp.transpose(t))
            d = real(0.5) * (d + wp.transpose(d))  # or the last digits grow from point to point: after 50 of a beam all were wrong
            r = -Place(gradient[s.points[k]]) - g * r2 - f * r1
        inverse[k] = d
        near[k] = f
        far[k] = g
        move[k] = r
        d2 = d1
        d1 = d
        r2 = r1
        r1 = r
        f1 = f
    largest = real(0.0)
    r1 = Place()
    r2 = Place()
    f1 = Block()
    g1 = Block()
    g2 = Block()
    for back in range(end - begin):
        k = end - 1 - back
        u = inverse[k] * move[k] - wp.transpose(f1) * r1 - wp.transpose(g2) * r2
        if s.held[k] != 0 or body[k] >= 0:
            u = Place()
        r2 = r1
        r1 = u
        f1 = near[k]
        g2 = g1
        g1 = far[k]
        move[k] = u
        largest = wp.max(largest, wp.length(u))
    if not largest <= real(tolerance * _GRAVITY * dt * dt):
        orders[_SOLVED] = 0


@wp.kernel
def _allow(s: Shape, reference: wp.array[wp.vec3], current: wp.array[wp.vec3], move: wp.array[wp.vec3], fractions: wp.array[float],
           radius: float, body: wp.array[int], share: wp.array[float]):
    k = wp.tid()
    i = s.points[k]
    if s.held[k] == 0 and body[k] < 0:
        wp.atomic_min(share, s.line[k], allowed(fractions[i], move[i], current[i] - reference[i], radius))


@wp.kernel
def _same(b: Bodies, tied: wp.array[int], group: wp.array[int], ends: Ends, share: wp.array[float], least: wp.array[real]):
    """Bodies and the lines on them go the same share of their way: each group that hangs together for itself."""
    for g in range(least.shape[0]):
        least[g] = real(1.0)
    for n in range(tied.shape[0]):
        who = ends.body[tied[n]]
        mine = group[n]
        least[mine] = wp.min(least[mine], real(share[tied[n]]))
        for side in range(2):
            if who[side] >= 0:
                least[mine] = wp.min(least[mine], real(b.share[who[side]]))
    for n in range(tied.shape[0]):
        who = ends.body[tied[n]]
        p = float(least[group[n]])
        share[tied[n]] = p
        for side in range(2):
            if who[side] >= 0:
                b.share[who[side]] = p


@wp.kernel
def _follow(s: Shape, current: wp.array[wp.vec3], move: wp.array[wp.vec3], share: wp.array[float], body: wp.array[int], out: wp.array[wp.vec3]):
    k = wp.tid()
    i = s.points[k]
    if s.held[k] == 0 and body[k] < 0:
        out[i] = current[i] + share[s.line[k]] * move[i]


@wp.kernel
def _stay(b: Bodies, first: wp.array[int], tied: wp.array[int], ends: Ends):
    i = wp.tid()
    mine = i
    if b.group.shape[0] > 0:
        mine = b.group[i]
    for n in range(tied.shape[0]):
        who = ends.body[tied[n]]
        for side in range(2):
            k = who[side]
            if k >= 0:
                if b.group.shape[0] > 0:
                    k = b.group[k]
                if k == mine:
                    for m in range(6):
                        b.step[i, m] = wp.float64(0.0)
                    if b.mass[i] > wp.float64(0.0):
                        set_goal(b, i)
                    return


@wp.kernel
def _place(s: Shape, x: wp.array[wp.vec3], move: wp.array[Place], body: wp.array[int], orders: wp.array[int], relative: int,
           proposal: wp.array[wp.vec3]):
    k = wp.tid()
    i = s.points[k]
    if s.held[k] == 0 and body[k] < 0 and orders[1] == 0:
        if relative != 0:
            proposal[i] = wp.vec3(move[k])
        else:
            proposal[i] = x[i] + wp.vec3(move[k])


@wp.kernel
def _ahead(s: Shape, velocity: wp.array[wp.vec3], dt: float, radius: float, out: wp.array[wp.vec3]):
    i = s.points[wp.tid()]
    way = dt * velocity[i]
    out[i] = out[i] + way * wp.min(1.0, 0.5 * (radius + s.thick[i]) / wp.max(wp.length(way), 1.0e-12))


@wp.kernel
def _begin(points: wp.array[int], inertial: wp.array[wp.vec3], target: wp.array[wp.vec3]):
    k = wp.tid()
    target[points[k]] = inertial[points[k]]


def together(ends, device):
    """ends: of each line the two bodies it is tied to, or -1. The number of the group each line belongs to: those of a group hang
    together through bodies."""
    group = list(range(len(ends)))
    for n, mine in enumerate(ends):
        for m in range(n):
            if {*mine} & {*ends[m]} - {-1} and group[m] != group[n]:
                old, new = group[n], group[m]
                group = [new if g == old else g for g in group]
    names = {g: k for k, g in enumerate(dict.fromkeys(group))}
    return torch.tensor([names[g] for g in group], dtype=torch.int32, device=device)


class Lines:
    """The buffers for one solver. Set solver.lines before the first step, and put a LineEnergy (energy/lines.py) around its energy.

    first: where each line begins among `points`, and the end. points: the vertices, line after line, pinned in the model without
    being among solver.pin_indices, unless held. length, stretch: of the segment (m, N) that begins at each place, bend: of the corner
    (N m) at the place behind it. held: places whose points are led. thickness: m, across, of each place. size: how many vertices
    the model has. free: see energy/lines.py. spring: N/m, by which another energy term holds a place. body: of
    solver.bodies, the one whose point a place is, or -1."""

    def __init__(self, first, points, length, stretch, bend, held, thickness, size, config, free=None, spring=None, body=None):
        whole = lambda a: a.to(torch.int32).contiguous()
        device, n, count = points.device, len(points), len(first) - 1
        make = lambda *s, dtype=torch.float32: torch.zeros((n, *s), dtype=dtype, device=device)
        self.first, self.points, self.length, self.stretch, self.bend = whole(first), whole(points), length, stretch, bend
        line = torch.repeat_interleave(torch.arange(count, device=device), first.diff().long())
        gone = torch.cat((length.new_zeros(1), length.double().cumsum(0)[:-1]))
        thick = torch.zeros(size, device=device)
        # Every surface counts as half a contact distance thick, and a line as at least that.
        radius = max(config.body_contact_radius, config.cloth_contact_radius)
        thick[points.long()] = (thickness / 2 - radius / 2).clamp_min(0).float()
        at = torch.full((size,), -1, device=device)
        at[points.long()] = torch.arange(n, device=device)
        # What does not give way holds a line as firmly as the line holds together, or a hard pull would draw it in.
        firm = (stretch / length).clamp(min=config.body_contact_stiffness, max=1.0e7)
        self.arrays = dict(points=self.points, at=whole(at), line=whole(line), along=(gone - gone[first[:-1].long()][line]).float(),
                           length=length, stretch=stretch, bend=bend, held=whole(held), thick=thick, firm=firm,
                           free=make(2, dtype=torch.int32) if free is None else whole(free))
        self.spring = make() if spring is None else spring
        self.body = make(dtype=torch.int32) - 1 if body is None else whole(body)
        starts, stops = first[:-1].long(), first[1:].long() - 1
        who = torch.stack((self.body[starts], self.body[stops]), 1)
        if int((self.body >= 0).sum()) != int((who >= 0).sum()):
            raise ValueError("Lines are tied to bodies at their ends only")
        self.tied = whole((who >= 0).any(1).nonzero().flatten())
        self.group = whole(together(who[self.tied.long()].tolist(), device))  # of tied lines: which hang together through bodies
        dtype = {wp.float64: torch.float64, wp.float32: torch.float32}[real]
        some = (lambda *s: torch.zeros((n if len(self.tied) else 0, *s), dtype=dtype, device=device))
        self.with_ends = [some(3, 3) for _ in range(2)]
        few = lambda *s: torch.zeros((count, *s), dtype=dtype, device=device)
        self.felt = dict(body=whole(who), aa=few(3, 3), ab=few(3, 3), bb=few(3, 3), a=few(3), b=few(3))
        self.ends_struct = Ends()
        for name, a in self.felt.items():
            setattr(self.ends_struct, name, from_torch(a, dtype=wp.vec2i if name == "body" else Block if a.dim() == 3 else Place))
        self.least = torch.ones(int(self.group.max()) + 1 if len(self.tied) else 0, dtype=dtype, device=device)
        self.after = None  # the bodies' steps
        self.shape = Shape()
        for name, a in self.arrays.items():
            self.arrays[name] = a = a.contiguous()
            setattr(self.shape, name, from_torch(a, dtype=wp.vec2i if name == "free" else None))
        self.widest = radius + 2 * float(thick.max())
        last = torch.zeros(n, dtype=torch.bool, device=device)
        last[first[1:].long() - 1] = True
        self.begins = (~last).nonzero().flatten()  # places where a segment begins
        self.ends = torch.stack((points[self.begins], points[self.begins + 1]), 1).long()
        self.inner = (self.begins[1:] == self.begins[:-1] + 1).nonzero().flatten()  # segments with another one behind
        self.sums = [make(9, dtype=torch.int64) for _ in range(2)]
        self.rows, self.factors = ([make(3, 3, dtype=dtype) for _ in range(3)] for _ in range(2))
        self.move = make(3, dtype=dtype)
        self.allowed = torch.ones(count, device=device)

    def pairs(self, solver, pairs, counts):
        """What the kernels over contact pairs take, the number of threads last. None without pairs."""
        if pairs is None or not max(len(pairs.vertex_ids), len(pairs.edge_a)):
            return None
        config, energy, material, t = solver.model.config, solver.base_energy, solver.model.material, from_torch
        if counts is None:
            counts = torch.tensor([len(pairs.vertex_ids), len(pairs.edge_a)], dtype=torch.int32, device=self.points.device)
        buckets = pairs.bucket_ends is not None and pairs.bucket_radius > 0
        stride = min(max(len(pairs.vertex_ids), len(pairs.edge_a)), 84 * 4 * 64)
        return [energy.static[1], energy.static[6], t(pairs.vertex_ids), t(pairs.face_ids), t(pairs.edge_a), t(pairs.edge_b),
                config.cloth_contact_radius, self.widest, config.cloth_contact_stiffness,
                material.friction if material.cloth_friction is None else material.cloth_friction, energy.friction_table,
                config.friction_eps * config.dt, solver.config.edge_eps, t(counts), energy._drift_stats_wp,
                t(pairs.bucket_ends if buckets else self.points[:0]), float(pairs.bucket_radius) if buckets else 0.0, stride]

    def note(self, solver, touch, x, start, pairs, counts):
        """For the straight step: the contacts of lines with soft things, at the lines' thickness."""
        about = self.pairs(solver, pairs, counts)
        if about is not None:
            self.launch(_note, about[-1], [self.shape, from_torch(x, dtype=wp.vec3), from_torch(start, dtype=wp.vec3), *about, touch])

    def follow(self, dat, reference, current, positions, bodies):
        """As far as the limiter lets every one of a line's points go: were only some held back, the segments between them and the others
        would get longer or shorter, and a segment hardly gives way."""
        v = lambda a: from_torch(a, dtype=wp.vec3)
        share, body = from_torch(self.allowed), from_torch(self.body)
        self.allowed.fill_(1.0)
        self.launch(_allow, len(self.points), [self.shape, v(reference), v(current), dat._disp_wp, dat._fractions_wp, dat.radius, body, share])
        if len(self.tied):
            self.launch(_same, 1, [bodies.struct, from_torch(self.tied), from_torch(self.group), self.ends_struct, share, from_torch(self.least)])
            bodies.place(positions)
        self.launch(_follow, len(self.points), [self.shape, v(current), dat._disp_wp, share, body, v(positions)])

    def stay(self, struct, count):
        """Where only whole objects move (balance.py), those on lines stay where they are: their own weight says nothing of how firmly the
        lines hold them."""
        if len(self.tied):
            self.launch(_stay, count, [struct, from_torch(self.first), from_torch(self.tied), self.ends_struct])

    def ahead(self, config, state):
        """Positions from which to look for obstacles, with the points of lines where they get to in this step, but no further than half
        their contact distance, so none comes out on the other side. On a round bar the plane that a point slides on is that of the place
        where it was looked for. From where the step begins it leans against the motion, by as much as the point turns in a step: that
        slowed a rope at 1 m/s on a bar of 6 cm like 0.06 more friction."""
        out = state.positions.clone()
        self.launch(_ahead, len(self.points), [self.shape, from_torch(state.velocity, dtype=wp.vec3), config.dt, config.body_contact_radius,
                                               from_torch(out, dtype=wp.vec3)])
        return out

    def begin(self, inertial, target):
        """A line's points set out where they would go without any force, not where gravity would take each by itself: at a clamped end
        that is a kink."""
        if target is not inertial:
            self.launch(_begin, len(self.points), [self.shape.points, from_torch(inertial, dtype=wp.vec3), from_torch(target, dtype=wp.vec3)])

    def launch(self, kernel, count, inputs):
        with wp.ScopedStream(warp_stream(self.points.device), sync_enter=False, sync_exit=False):
            wp.launch(kernel, count, device=str(self.points.device), inputs=inputs)

    def solve(self, solver, x, start, gradient, planes, pairs, counts, proposal, relative=False):
        """One Newton step of every line. Their points' new places go into proposal, or their moves (relative)."""
        t, v = from_torch, lambda a: from_torch(a, dtype=wp.vec3)
        config, move = solver.model.config, t(self.move, dtype=Place)
        sums, first = [t(a) for a in self.sums], t(self.first)
        rows, factors = ([t(a, dtype=Block) for a in of] for of in (self.rows, self.factors))
        none = x.new_zeros((0, 0, 3))
        body = [none] * 3 if planes is None else [planes.collision_points, planes.collision_displacement, planes.collision_normals]
        about = self.pairs(solver, pairs, counts)
        if about is not None:
            self.launch(_contacts, about[-1], [self.shape, v(x), v(start), *about, *sums])
        self.launch(_rows, len(self.points), [
            self.shape, first, t(solver.model.vertex_mass), config.dt, v(x), v(start), *map(v, body), config.body_contact_radius,
            config.body_contact_stiffness, solver.model.material.friction, solver.base_energy.friction_table, config.friction_eps * config.dt,
            *sums, t(self.spring), *rows])
        bodies, tied, body, orders = solver.bodies, t(self.tied), t(self.body), solver.guard.orders_wp
        self.launch(_solve, len(self.first) - 1, [self.shape, first, v(gradient), body, config.dt, *rows, *factors, move, orders,
                                                  solver.guard.tolerance])
        if len(self.tied):
            if self.after is None or len(self.after) != bodies.count:
                self.after = torch.zeros((bodies.count, 6), device=x.device)
            struct, ends, after, own, one, two = bodies.struct, self.ends_struct, t(self.after), *rows
            with_ends = [t(a, dtype=Block) for a in self.with_ends]
            self.launch(_reach, len(self.tied), [first, tied, one, two, own, *factors, move, *with_ends, ends])
            self.launch(_bodies, bodies.count, [self.shape, struct, first, tied, ends, v(x), orders, after])
            self.launch(_go, bodies.count, [struct, orders, after])
            self.launch(_along, len(self.points), [self.shape, struct, first, ends, v(x), *with_ends, move])
        if len(self.tied):
            bodies.place(proposal, x if relative else None)
        self.launch(_place, len(self.points), [self.shape, v(x), move, body, orders, int(relative), v(proposal)])
