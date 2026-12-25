"""What the contacts do to each piece of a breakable body, for the check whether it breaks (engine/scene/breaking.py).

After a step, outside the recorded graph and without a wait: all contacts once more where they are now. Sums are whole
numbers, as in sums.py, so that they do not depend on the order of the threads."""

import warp as wp

from ..energy.contact import contact_potential
from ..energy.kernels import FrictionTable, _contact_bucket_limit, _ee_cull_and_closest, _vt_cull_and_closest, pair_friction
from .rigid import Bodies, slip_force, spin_speed

wp.set_module_options({"enable_backward": False})

FORCE = wp.constant(2.0 ** 20)  # units in a N, a Nm or a W
YIELD = wp.constant(2.0 ** 60)  # units in a N/Pa


@wp.struct
class Pieces:
    piece: wp.array[wp.int32]  # of each point the piece that it belongs to, -1 for none
    whole: wp.array[wp.int32]  # of each piece its object, counted among those that can break
    rest: wp.array[wp.vec3d]  # of each piece its middle at the start
    began: wp.array[wp.vec3d]  # of each body its middle at the start
    give: wp.array[wp.float64]  # of each body (1 - poisson^2) / young, 0 for a soft one, last that of what is fixed
    step: wp.array[wp.int32]  # which step of the batch this is
    # Before each step of a batch, and after the last: [step, point]
    place: wp.array2d[wp.vec3]
    speed: wp.array2d[wp.vec3]
    # For each step of a batch:
    load: wp.array3d[wp.int64]  # [step, piece, 6] force and torque about its middle
    other: wp.array3d[wp.int64]  # [step, object x (bodies + 1), 6] the same on each body that touches the object
    meets: wp.array3d[wp.int64]  # [step, object, 3] of hard things: load, load x approaching speed, load x give
    c: wp.array2d[wp.vec3d]  # [step, body]
    q: wp.array2d[wp.quatd]
    spin: wp.array2d[wp.vec3d]


@wp.func
def in_whole(x: wp.float64, unit: float):
    return wp.int64(wp.rint(x * wp.float64(unit)))


@wp.func
def put(sums: wp.array3d[wp.int64], step: int, row: int, force: wp.vec3d, torque: wp.vec3d):
    for k in range(3):
        wp.atomic_add(sums, step, row, k, in_whole(force[k], FORCE))
        wp.atomic_add(sums, step, row, 3 + k, in_whole(torque[k], FORCE))


@wp.func
def feel(b: Bodies, p: Pieces, step: int, i: int, other: int, at: wp.vec3d, force: wp.vec3d, load: float, towards: float):
    """A contact at `at` on the side of point i. other: the body of the other side, -1 for none."""
    n = p.piece[i]
    if n < 0:
        return
    k, g = b.owner[i], p.whole[n]
    middle = b.c[k] + wp.quat_rotate(b.q[k], p.rest[n] - p.began[k])
    put(p.load, step, n, force, wp.cross(at - middle, force))
    count = b.mass.shape[0]
    row, give = count, wp.float64(0.0)
    if other >= 0:
        row = other
        give = p.give[other]
    else:
        give = p.give[count]
    if give <= wp.float64(0.0):
        return
    arm = wp.vec3d()
    if other >= 0:
        arm = at - b.c[other]
    put(p.other, step, g * (count + 1) + row, -force, wp.cross(arm, -force))
    wp.atomic_add(p.meets, step, g, 0, in_whole(wp.float64(load), FORCE))
    wp.atomic_add(p.meets, step, g, 1, in_whole(wp.float64(load) * wp.float64(wp.max(towards, 0.0)), FORCE))
    wp.atomic_add(p.meets, step, g, 2, in_whole(wp.float64(load) * give, YIELD))


@wp.func
def both(b: Bodies, p: Pieces, step: int, ids: wp.vec4i, w: wp.vec4, separation: wp.vec3, x: wp.array[wp.vec3], radius: float, stiffness: float, friction: float, epsilon: float):
    d = wp.length(separation)
    if d >= radius or d <= 0.0:
        return
    one, other = b.owner[ids[0]], b.owner[ids[3]]
    k_all = stiffness
    if one >= 0 and other >= 0:
        k_all = wp.max(stiffness, wp.max(b.stiffness[one], b.stiffness[other]))
    _, load = contact_potential(d, radius, k_all)
    n = separation / d
    slip, speed, middle = wp.vec3(0.0), wp.vec3(0.0), wp.vec3(0.0)
    for k in range(4):
        slip += w[k] * (x[ids[k]] - p.place[step, ids[k]])
        speed += w[k] * p.speed[step, ids[k]]
        middle += 0.5 * wp.abs(w[k]) * x[ids[k]]
    force = wp.vec3d(load * n - slip_force(slip, n, friction * load, epsilon))
    towards = -wp.dot(speed, n)
    at = wp.vec3d(middle)
    if one < 0:  # a point of soft matter, or of what belongs to no body
        feel(b, p, step, ids[3], other, at, -force, 0.0, 0.0)
        return
    if other < 0:
        feel(b, p, step, ids[0], one, at, force, 0.0, 0.0)
        return
    feel(b, p, step, ids[0], other, at, force, load, towards)
    feel(b, p, step, ids[3], one, at, -force, load, towards)


@wp.kernel(module="unique", grid_stride=False, module_options={"enable_backward": False})
def _feel(b: Bodies, p: Pieces, dt: float, x: wp.array[wp.vec3],
          points: wp.array2d[wp.vec3], shift: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3],
          body_radius: float, body_stiffness: float, faces: wp.array2d[wp.int32], edges: wp.array2d[wp.int32],
          vertices: wp.array[wp.int32], face_ids: wp.array[wp.int32], edge_a: wp.array[wp.int32], edge_b: wp.array[wp.int32],
          radius: float, stiffness: float, friction: float, table: FrictionTable, epsilon: float, edge_epsilon: float,
          pair_counts: wp.array[int], drift: wp.array[wp.int32], bucket_ends: wp.array[wp.int32], bucket_radius: float,
          stride: int):
    tid, step = wp.tid(), p.step[0]
    if tid < b.mass.shape[0]:
        p.c[step, tid] = b.c[tid]
        p.q[step, tid] = b.q[tid]
        p.spin[step, tid] = b.spin[tid]
    if tid < b.index.shape[0]:
        i = b.index[tid]
        k = b.owner[i]
        if p.piece[i] >= 0:
            k_all = wp.max(body_stiffness, b.stiffness[k])
            for shape in range(points.shape[1]):
                n = normals[i, shape]
                _, load = contact_potential(wp.dot(x[i] - points[i, shape], n), body_radius, k_all)
                if load > 0.0:
                    mu = friction
                    if table.pairs.shape[0] > 0:
                        mu = table.pairs[table.ids[i], table.obstacles[shape]]
                    slip = x[i] - p.place[step, i] - shift[i, shape]
                    force = wp.vec3d(load * n - slip_force(slip, n, mu * load, epsilon))
                    feel(b, p, step, i, -1, wp.vec3d(x[i]), force, load, -wp.dot(p.speed[step, i] - shift[i, shape] / dt, n))
    count = _contact_bucket_limit(drift, bucket_ends, bucket_radius, radius, 0, int(pair_counts[0]))
    for pair in range(tid, count, stride):
        face = int(face_ids[pair])
        ids = wp.vec4i(int(vertices[pair]), faces[face, 0], faces[face, 1], faces[face, 2])
        if b.owner[ids[0]] == b.owner[ids[3]] or (p.piece[ids[0]] < 0 and p.piece[ids[3]] < 0):
            continue
        hit, separation, bary = _vt_cull_and_closest(x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], radius)
        if hit:
            both(b, p, step, ids, wp.vec4(1.0, -bary[0], -bary[1], -bary[2]), separation, x, radius, stiffness,
                 pair_friction(friction, table, ids), epsilon)
    count = _contact_bucket_limit(drift, bucket_ends, bucket_radius, radius, 1, int(pair_counts[1]))
    for pair in range(tid, count, stride):
        e, f = int(edge_a[pair]), int(edge_b[pair])
        ids = wp.vec4i(edges[e, 0], edges[e, 1], edges[f, 0], edges[f, 1])
        if b.owner[ids[0]] == b.owner[ids[3]] or (p.piece[ids[0]] < 0 and p.piece[ids[3]] < 0):
            continue
        hit, separation, st = _ee_cull_and_closest(x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], radius, edge_epsilon)
        if hit:
            both(b, p, step, ids, wp.vec4(1.0 - st[0], st[0], st[1] - 1.0, -st[1]), separation, x, radius,
                 stiffness, pair_friction(friction, table, ids), epsilon)


@wp.kernel
def _clear(p: Pieces):
    """Room for this step's sums: a batch can be taken again."""
    n, k = wp.tid()
    step = p.step[0]
    if n < p.load.shape[1]:
        p.load[step, n, k] = wp.int64(0)
    if n < p.other.shape[1]:
        p.other[step, n, k] = wp.int64(0)
    if n < p.meets.shape[1] and k < 3:
        p.meets[step, n, k] = wp.int64(0)


@wp.kernel
def _ready(b: Bodies, p: Pieces, first: int, x: wp.array[wp.vec3], v: wp.array[wp.vec3]):
    """Where the points are for the next step, and how fast: those of a body as the body goes. first: 1 before a batch."""
    i = wp.tid()
    step = p.step[0] + 1 - first
    if first != 0:
        step = 0
    k = b.owner[i]
    p.place[step, i] = x[i]
    p.speed[step, i] = v[i]
    if k >= 0:
        if b.mass[k] > wp.float64(0.0):
            p.speed[step, i] = wp.vec3(b.v[k] + wp.cross(spin_speed(b, k, b.q[k]), wp.vec3d(x[i]) - b.c[k]))
