"""Rigid bodies that move by themselves, solved together with the soft points.

A body's surface points are points of the model like any other: contact, friction and the move limiter
see them, and work out the forces on them in every iteration. To the network they are pinned. Here those
forces are added up to one force and one torque for each body, and in the same iteration all bodies make a
Newton step together: six numbers each, joined where bodies touch each other. Their points then follow
exactly, all of a body's by the same share of the way when the limiter allows less than the whole.

Place, turning and momentum are kept in double precision, and the turning follows the textbook: angular
momentum stays what it is until a contact changes it. Sums are whole numbers, as in sums.py.

Contacts that the network has no part in, with obstacles and between bodies, are as stiff as the body's
mass asks for (STOPS). With NeDO's stiffness, made for soft points, the corner of a falling steel cube went
7 mm into the floor, and a stack of ten steel boxes buckled.
"""
import torch
import warp as wp

from ..energy.contact import contact_potential
from ..energy.kernels import (FrictionTable, _contact_bucket_limit, _ee_cull_and_closest, _vt_cull_and_closest,
                              pair_friction)
from ..warp_utils import KernelLauncher, from_torch, warp_stream

wp.set_module_options({"enable_backward": False})

# What bodies add up is written in whole numbers of a unit that is a power of 2. An int64 holds 2^63 of them and then
# changes its sign, so the unit follows from the mass (units): this many contacts of a body at once, each pressed
# together to nothing, still add up to an eighth of that.
CONTACTS = 2 ** 22
_FULL = wp.constant(2.0 ** 61)  # a sum beyond this is reported
MOST_FRICTION = 2.0  # coefficient that the units allow for
FINEST = 40, 16  # powers of 2: into how many units a newton and a N/m are divided at most
Part = wp.types.vector(length=27, dtype=wp.float32)  # one row of Bodies.sums
Units = wp.types.vector(length=27, dtype=wp.int64)  # the same in whole numbers
Six = wp.types.vector(length=6, dtype=wp.int64)
Inert = wp.types.vector(length=21, dtype=wp.int64)
LANES = 8
HARD = 0.4  # of the tolerance is what a loose hard body may keep: 0.01 weights at the 0.025 of scenes
MOST = 128  # bodies: _together works on them in one group of threads
MANY = 20000  # points of soft and hard objects from which on _collect_many adds up their contacts (balance.py)
DRIVE = 100.0  # times its inertia: how strongly a drive that has the strength keeps a body on a rail at its speed
ACROSS = 1.0e4  # times what it has along its rail: how firmly a body stays on it for what touches it
STOPS = 5.0  # m/s: a body that falls on a single point this fast is stopped within the contact distance


@wp.struct
class Bodies:
    """c, q, v, spin: centre, turn, velocity and angular momentum at the start of the time step. Within it a
    body has got as far as `share` of its last `step`, a move and a turn, from c_from, q_from."""
    owner: wp.array[wp.int32]  # of each vertex of the model, -1 for none
    index: wp.array[wp.int32]  # the vertex that each of their points is
    carries: wp.array[wp.int32]  # whether cells hang on it (hung.py). Empty if on none
    worst: wp.array[float]  # the largest force that is left on one of those
    group: wp.array[wp.int32]  # whose row counts for each of them, if some are parts of a soft object (joined.py)
    lead: wp.array[wp.int32]  # of their points: whether it is its body's first
    local: wp.array[wp.vec3d]
    point: wp.array[float]  # with soft objects among them (balance.py): mass / dt^2 of each of these points
    inert: wp.array2d[wp.int64]  # and what that adds up to for each object: the last 21 numbers of a row of sums
    net: wp.array2d[wp.int64]  # and the force and torque on it, in LANES parts: all points adding to one was slow
    own: wp.array[wp.vec3]  # what the network is about to move each soft point by, if they are to allow for it
    mass: wp.array[wp.float64]
    stiffness: wp.array[float]  # of contacts with obstacles and other bodies
    unit: wp.array[wp.vec2]  # how many units a newton has in the body's sums, and a N/m. Of two bodies the fewer count
    full: wp.array[wp.int32]  # whether a sum has come near what an int64 holds
    inertia: wp.array[wp.mat33d]  # about the centre, in the body's own axes
    c: wp.array[wp.vec3d]
    q: wp.array[wp.quatd]
    v: wp.array[wp.vec3d]
    spin: wp.array[wp.vec3d]
    before: wp.array[wp.vec3d]  # the velocity one step earlier
    held: wp.array[wp.int32]  # whether the body is led in this time step: to where, and with what momentum
    c_held: wp.array[wp.vec3d]
    q_held: wp.array[wp.quatd]
    spin_held: wp.array[wp.vec3d]
    c_free: wp.array[wp.vec3d]  # where it would be without contacts
    q_free: wp.array[wp.quatd]
    c_from: wp.array[wp.vec3d]
    q_from: wp.array[wp.quatd]
    step: wp.array2d[wp.float64]
    # With the network (balance.py) soft objects go only a part of their step, the same for all, so that none of
    # their points moves further than `most`.
    alone: wp.array2d[wp.float64]  # the hard bodies' step if no soft object moved
    reach: wp.array[float]  # how far a soft object's points are from c_at, 0 for a hard one
    most: wp.array[float]
    part: wp.array[float]
    share: wp.array[float]
    c_at: wp.array[wp.vec3d]  # where their points were last put
    c_to: wp.array[wp.vec3d]  # where the whole step leads
    r_to: wp.array[wp.mat33d]
    c_best: wp.array[wp.vec3d]
    q_best: wp.array[wp.quatd]
    # For each two bodies, first times second, what their contacts add up to: force 3, torque 3 and the upper
    # triangle of the matrix, 21, all about the first one's centre. The second feels the opposite. In the
    # row of a body with itself: all other forces on it.
    sums: wp.array2d[wp.int64]
    touch: wp.array[wp.int32]  # whether there is anything in that row
    factor: wp.array2d[float]
    right: wp.array2d[wp.float64]
    # Bodies on a rail (RigidBodies.lay): of each body the direction 3, 0 if it has none, where it started 3, a speed
    # that something of limited strength drives it at, that strength, a push, and how far it may get. Empty if on none.
    rails: wp.array2d[wp.float64]
    # In a run with things that break: the smallest number of the free bodies that touch each other, itself included,
    # directly or through others, -1 if something else acts on one of them. And their momentum 3, angular momentum 3,
    # energy of motion, and whether the limiter held one of them back.
    cluster: wp.array[wp.int32]
    due: wp.array2d[wp.float64]
    tie: wp.array[float]  # N/m along the rail, of what an energy term holds it with (engine/physics/parting.py)


@wp.func
def rail(b: Bodies, i: int):
    """The direction in which body i alone can move, 0 if it is free."""
    if i >= b.rails.shape[0]:
        return wp.vec3d()
    return wp.vec3d(b.rails[i, 0], b.rails[i, 1], b.rails[i, 2])


@wp.func
def travel(b: Bodies, i: int, c: wp.vec3d):
    return wp.dot(rail(b, i), c - wp.vec3d(b.rails[i, 3], b.rails[i, 4], b.rails[i, 5]))


@wp.func
def along_rail(b: Bodies, i: int, step: wp.array2d[wp.float64]):
    """Leave of a body's step what goes along its rail, and no further than it may get."""
    d = rail(b, i)
    if wp.length_sq(d) == wp.float64(0.0) or b.held[i] != 0:
        return
    far = d[0] * step[i, 0] + d[1] * step[i, 1] + d[2] * step[i, 2]
    far = wp.min(far, wp.max(b.rails[i, 9] - travel(b, i, b.c_from[i]), wp.float64(0.0)))
    for k in range(3):
        step[i, k] = far * d[k]
        step[i, 3 + k] = wp.float64(0.0)


@wp.func
def centre_now(b: Bodies, i: int):
    return b.c_from[i] + wp.float64(b.share[i]) * wp.vec3d(b.step[i, 0], b.step[i, 1], b.step[i, 2])


@wp.func
def turn_now(b: Bodies, i: int):
    return turned(wp.float64(b.share[i]) * wp.vec3d(b.step[i, 3], b.step[i, 4], b.step[i, 5]), b.q_from[i])


@wp.func
def set_goal(b: Bodies, i: int):
    """After a new step: all of it is to be gone."""
    b.share[i] = 1.0
    b.c_to[i] = centre_now(b, i)
    b.r_to[i] = wp.quat_to_matrix(turn_now(b, i))


@wp.func
def head_for(b: Bodies, i: int, c: wp.vec3d, q: wp.quatd):
    """Set the step that leads from c_from, q_from there."""
    move = c - b.c_from[i]
    turn = way(q, b.q_from[i])
    for k in range(3):
        b.step[i, k] = move[k]
        b.step[i, 3 + k] = turn[k]
    set_goal(b, i)


# Turns within an iteration are small, and sin, cos and atan2 are slow in double precision: up to SMALL rad
# series give all digits.
_SMALL = wp.constant(wp.float64(0.05))


@wp.func
def turned(w: wp.vec3d, q: wp.quatd):
    """q, turned further by the vector w."""
    a = wp.length(w)
    h = wp.float64(0.25) * a * a  # half the angle, squared
    s = wp.float64(0.5) * (wp.float64(1.0) - h / wp.float64(6.0) * (wp.float64(1.0) - h / wp.float64(20.0) * (
        wp.float64(1.0) - h / wp.float64(42.0))))
    c = wp.float64(1.0) - h / wp.float64(2.0) * (wp.float64(1.0) - h / wp.float64(12.0) * (
        wp.float64(1.0) - h / wp.float64(30.0) * (wp.float64(1.0) - h / wp.float64(56.0))))
    if a > _SMALL:
        s = wp.sin(wp.float64(0.5) * a) / a
        c = wp.cos(wp.float64(0.5) * a)
    return wp.normalize(wp.quatd(w[0] * s, w[1] * s, w[2] * s, c) * q)


@wp.func
def way(q: wp.quatd, start: wp.quatd):
    """The turn that leads from start to q, as a vector."""
    d = q * wp.quat_inverse(start)
    v = wp.vec3d(d[0], d[1], d[2])
    w = d[3]
    if w < wp.float64(0.0):
        v, w = -v, -w
    s = wp.length(v)
    if s < wp.float64(0.5) * _SMALL:
        h = s * s
        return v * (wp.float64(2.0) + h * (wp.float64(1.0 / 3.0) + h * (wp.float64(3.0 / 20.0) + h * (
            wp.float64(5.0 / 56.0) + h * wp.float64(35.0 / 576.0)))))
    return v * (wp.float64(2.0) * wp.atan2(s, w) / s)


@wp.func
def left_inverse(t: wp.vec3d):
    """What turns a small further turn into the change of `way`."""
    a = wp.length(t)
    k = wp.skew(t)
    f = wp.float64(1.0 / 12.0) + a * a * (wp.float64(1.0 / 720.0) + a * a * (wp.float64(1.0 / 30240.0) + a * a
                                                                          * wp.float64(1.0 / 1209600.0)))
    if a > _SMALL:
        f = wp.float64(1.0) / (a * a) - (wp.float64(1.0) + wp.cos(a)) / (wp.float64(2.0) * a * wp.sin(a))
    return wp.identity(3, dtype=wp.float64) - wp.float64(0.5) * k + f * (k * k)


@wp.func
def spin_speed(b: Bodies, i: int, q: wp.quatd):
    r = wp.quat_to_matrix(q)
    return r * (wp.inverse(b.inertia[i]) * (wp.transpose(r) * b.spin[i]))


@wp.kernel
def _begin(b: Bodies, dt: wp.float64, damping: wp.float64, gravity: wp.float64):
    i = wp.tid()
    if b.held[i] != 0:
        b.v[i] = (b.c_held[i] - b.c[i]) / dt
        b.spin[i] = b.spin_held[i]
        b.c_free[i] = b.c_held[i]
        b.q_free[i] = b.q_held[i]
        b.c_from[i] = b.c[i]
        b.q_from[i] = b.q[i]
        head_for(b, i, b.c_held[i], b.q_held[i])
        return
    b.v[i] = b.v[i] * damping
    b.spin[i] = b.spin[i] * damping
    fall = gravity * dt * dt
    d = rail(b, i)
    if wp.length_sq(d) > wp.float64(0.0):
        b.v[i] = wp.dot(d, b.v[i]) * d
        b.spin[i] = wp.vec3d()
        c = b.c[i] + dt * b.v[i]
        fall = -d[1] * fall
        b.c_free[i] = c + fall * d
        b.q_free[i] = b.q[i]
        gained = wp.clamp(wp.dot(b.v[i] - b.before[i], d) * dt, wp.min(fall, wp.float64(0.0)), wp.max(fall, wp.float64(0.0)))
        b.c_from[i] = b.c[i]
        b.q_from[i] = b.q[i]
        goal = c + gained * d
        # Not past where it is stopped: along_rail() lets no move go further, and none takes this start back.
        past = travel(b, i, goal) - wp.max(b.rails[i, 9], travel(b, i, b.c[i]))
        if past > wp.float64(0.0):
            goal -= past * d
        head_for(b, i, goal, b.q[i])
        return
    c = b.c[i] + dt * b.v[i]
    b.c_free[i] = c - wp.vec3d(wp.float64(0.0), fall, wp.float64(0.0))
    q = b.q[i]
    h = dt / wp.float64(8.0)
    for _ in range(8):
        middle = turned(wp.float64(0.5) * h * spin_speed(b, i, q), q)
        q = turned(h * spin_speed(b, i, middle), q)
    b.q_free[i] = q
    # As NeDO starts its points: with as much of the fall as the last step had.
    drop = wp.clamp((b.before[i][1] - b.v[i][1]) * dt, wp.float64(0.0), fall)
    b.c_from[i] = b.c[i]
    b.q_from[i] = b.q[i]
    head_for(b, i, c - wp.vec3d(wp.float64(0.0), drop, wp.float64(0.0)), q)


@wp.kernel
def _place(b: Bodies, origin: wp.array[wp.vec3], out: wp.array[wp.vec3]):
    """Where each point is now, or how far that is from origin if one is given."""
    i = wp.tid()
    at = b.index[i]
    k = b.owner[at]
    x = b.c_to[k] + b.r_to[k] * b.local[i]
    if b.share[k] < 1.0:
        x = centre_now(b, k) + wp.quat_rotate(turn_now(b, k), b.local[i])
    if b.lead[i] != 0:
        b.c_at[k] = b.c_to[k]
        if b.share[k] < 1.0:
            b.c_at[k] = centre_now(b, k)
    if origin.shape[0] != 0:
        x -= wp.vec3d(origin[at])
    out[at] = wp.vec3(x)


@wp.func
def whole(x: float, unit: float):
    """x in units of 1 / unit, a power of 2. Single precision holds the product exactly, and the GPU works in it many
    times faster than in double."""
    return wp.int64(wp.rint(x * unit))


@wp.func
def units_of(b: Bodies, one: int, other: int):
    """Those of a row. What two bodies do to each other is one number for both."""
    return wp.min(b.unit[one], b.unit[other])


@wp.func
def led(b: Bodies, k: int):
    """Whether nobody reads what is added up for this body alone: it goes where it is told (_newton). As a part of a
    soft object that moves as a whole it counts all the same (joined.py)."""
    return b.held[k] != 0 and b.group.shape[0] == 0


@wp.func
def unread(b: Bodies, one: int, other: int):
    """Whether what two surfaces do to each other is all for a led body: the other one belongs to none."""
    return (one < 0 and other >= 0 and led(b, wp.max(other, 0))) or (other < 0 and one >= 0 and led(b, wp.max(one, 0)))


@wp.func
def add_part(b: Bodies, one: int, other: int, part: Part):
    # For pairs of surfaces: threads side by side mostly have different rows there, and add_together took longer.
    row, per = one * b.mass.shape[0] + other, units_of(b, one, other)
    for k in range(27):
        unit = per[1]
        if k < 6:
            unit = per[0]
        if part[k] != 0.0:
            wp.atomic_add(b.sums, row, k, whole(part[k], unit))
    b.touch[row] = 1


# All 32 threads that run together come here, also those with nothing to add (row -1). Mostly they add to the same row, and
# then do so as one: hundreds of threads that write to one place wait for each other. All of them have to call it equally
# often, in a kernel without grid_stride whose size is a multiple of 256 (warps).
_ADD_TOGETHER = r"""
#if defined(__CUDA_ARCH__)
    const unsigned ALL = 0xFFFFFFFFu;
    const unsigned some = __ballot_sync(ALL, row >= 0);
    if (some == 0) return;
    const int common = __shfl_sync(ALL, row, __ffs(some) - 1);
    if (__all_sync(ALL, row < 0 || row == common) && (some & (some - 1)) != 0) {
        const bool first = (threadIdx.x & 31) == 0;
        for (int k = 0; k < COUNT; ++k) {
            long long v = row >= 0 ? part[k] : 0;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(ALL, v, o);
            if (first && v != 0) atomicAdd((unsigned long long*)&sums.data[common * sums.shape[1] + k], (unsigned long long)v);
        }
        if (first) TOUCHED(common);
        return;
    }
    if (row < 0) return;
    for (int k = 0; k < COUNT; ++k)
        if (part[k] != 0) atomicAdd((unsigned long long*)&sums.data[row * sums.shape[1] + k], (unsigned long long)part[k]);
#else
    if (row < 0) return;
    for (int k = 0; k < COUNT; ++k) sums.data[row * sums.shape[1] + k] += part[k];
#endif
    TOUCHED(row);
"""


@wp.func_native("""
#if defined(__CUDA_ARCH__)
    return __nvvm_vote_any_sync(0xffffffff, wanted);
#else
    return wanted;
#endif
""")
def any_beside(wanted: wp.bool) -> wp.bool:
    """Whether one of 32 threads side by side wants it. Where none does, all of them can stop: add_together needs all or
    none."""
    ...


@wp.func_native(_ADD_TOGETHER.replace("COUNT", "27").replace("TOUCHED(common)", "touch.data[common] = 1").replace("TOUCHED(row)", "touch.data[row] = 1"))
def add_together(row: wp.int32, part: Units, sums: wp.array2d[wp.int64], touch: wp.array[wp.int32]):
    """Add to a row of Bodies.sums."""
    ...


@wp.func_native(_ADD_TOGETHER.replace("COUNT", "6").replace("TOUCHED(common)", "").replace("TOUCHED(row)", ""))
def add_net(row: wp.int32, part: Six, sums: wp.array2d[wp.int64]):
    """Add to a row of Bodies.net."""
    ...


@wp.func_native(_ADD_TOGETHER.replace("COUNT", "21").replace("TOUCHED(common)", "").replace("TOUCHED(row)", ""))
def add_inert(row: wp.int32, part: Inert, sums: wp.array2d[wp.int64]):
    """Add to a row of Bodies.inert."""
    ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
    const unsigned ALL = 0xFFFFFFFFu;
    unsigned left = __ballot_sync(ALL, row >= 0);
    while (left != 0) {
        const int first = __ffs(left) - 1, common = __shfl_sync(ALL, row, first);
        const bool mine = row == common;
        const unsigned group = __ballot_sync(ALL, mine);
        left &= ~group;
        long long v[27];
        #pragma unroll
        for (int k = 0; k < 27; ++k) v[k] = mine ? part[k] : 0;
        if ((group & (group - 1)) != 0) {
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                #pragma unroll
                for (int k = 0; k < 27; ++k) v[k] += __shfl_xor_sync(ALL, v[k], o);
            }
        }
        if ((threadIdx.x & 31) == first) {
            #pragma unroll
            for (int k = 0; k < 27; ++k) if (v[k] != 0) atomicAdd((unsigned long long*)&sums.data[common * sums.shape[1] + k], (unsigned long long)v[k]);
            touch.data[common] = 1;
        }
    }
#else
    if (row < 0) return;
    for (int k = 0; k < 27; ++k) sums.data[row * sums.shape[1] + k] += part[k];
    touch.data[row] = 1;
#endif
""")
def add_by_row(row: wp.int32, part: Units, sums: wp.array2d[wp.int64], touch: wp.array[wp.int32]):
    """add_together for threads that may have several rows: those of one row add among themselves, row after row."""
    ...


@wp.func
def in_units(b: Bodies, one: int, other: int, part: Part):
    per = units_of(b, one, other)
    out = Units()
    for k in range(27):
        unit = per[1]
        if k < 6:
            unit = per[0]
        out[k] = whole(part[k], unit)
    return out


@wp.func
def push(arm: wp.vec3, force: wp.vec3):
    """A force at the end of an arm, as the first six numbers of a row."""
    torque = wp.cross(arm, force)
    out = Part()
    for k in range(3):
        out[k] = force[k]
        out[3 + k] = torque[k]
    return out


@wp.func
def resistance(arm: wp.vec3, normal: wp.vec3, along: float, across: float):
    """The matrix of a contact at the end of an arm that resists with `along` in its normal's direction and
    with `across` at right angles, as the last 21 numbers of a row."""
    k = across * wp.identity(3, dtype=wp.float32) + (along - across) * wp.outer(normal, normal)
    r = wp.skew(arm)
    kr = -k * r
    rr = r * kr
    out = Part()
    slot = int(6)
    for i in range(3):
        for j in range(i, 3):
            out[slot] = k[i, j]
            slot += 1
        for j in range(3):
            out[slot] = kr[i, j]
            slot += 1
    for i in range(3):
        for j in range(i, 3):
            out[slot] = rr[i, j]
            slot += 1
    return out


@wp.func
def grip(slip: wp.vec3, normal: wp.vec3, load: float, epsilon: float):
    """Friction over slip: how strongly it holds against a further small move."""
    d = wp.length(slip - wp.dot(slip, normal) * normal)
    if d < epsilon:
        return load * (2.0 - d / epsilon) / epsilon
    return load / d


@wp.func
def slip_force(slip: wp.vec3, normal: wp.vec3, load: float, epsilon: float):
    """The gradient of friction with this load, as in energy/contact.py."""
    return grip(slip, normal, load, epsilon) * (slip - wp.dot(slip, normal) * normal)


@wp.func
def resist(normal: wp.vec3, along: float, across: float, move: wp.vec3):
    """How the force of such a contact changes by a move."""
    return across * move + (along - across) * wp.dot(normal, move) * normal


@wp.func
def network_moves(b: Bodies, i: int):
    """Nothing for a point of a hard body: the network has no say there."""
    k = b.owner[i]
    if k >= 0:
        if b.stiffness[k] > 0.0:
            return wp.vec3(0.0)
    return b.own[i]


@wp.func
def contact_part(b: Bodies, ids: wp.vec4i, w: wp.vec4, two: bool, separation: wp.vec3,
            x: wp.array[wp.vec3], current: wp.array[wp.vec3], radius: float, stiffness: float, friction: float,
            epsilon: float):
    """What a pair of surfaces adds to the bodies it belongs to: the two that name the row, -1 for none, and the numbers."""
    d = wp.length(separation)
    if d >= radius or d <= 0.0:
        return -1, -1, Part()
    one, other = int(b.owner[ids[0]]), int(b.owner[ids[3]])
    n = separation / d
    slip = wp.vec3(0.0)
    middle = wp.vec3(0.0)  # between the two surfaces
    split = 1
    if two:
        split = 2
    for k in range(4):
        slip += w[k] * (x[ids[k]] - current[ids[k]])
        if k < split:
            middle += 0.5 * w[k] * x[ids[k]]
        else:
            middle -= 0.5 * w[k] * x[ids[k]]
    about, second = wp.min(one, other), wp.max(one, other)
    if one < 0 or other < 0:
        about, second = second, about
    if about < 0:  # at the border of a rigid zone a face has points of a body and free ones: this end is free on both sides
        return -1, -1, Part()
    if about != one:  # what the other side feels
        n = -n
        slip = -slip
    arm = wp.vec3(wp.vec3d(middle) - b.c_at[about])
    k_all = stiffness
    part = Part()
    beside = about
    if second >= 0:
        # Stiffer than the forces already in the gradient: what is missing is added here.
        if b.stiffness[one] > 0.0 and b.stiffness[other] > 0.0:  # none for soft objects
            k_all = wp.max(stiffness, wp.max(b.stiffness[one], b.stiffness[other]))
        _, more = contact_potential(d, radius, k_all - stiffness)
        part = push(arm, slip_force(slip, n, friction * more, epsilon) - more * n)
        beside = second
    _, load = contact_potential(d, radius, k_all)
    along, across = 2.0 * k_all * (radius - d) / radius, grip(slip, n, friction * load, epsilon)
    part += resistance(arm, n, along, across)
    if b.own.shape[0] > 0:
        # Soft objects allow for what the network's own moves change here. A hard one must not: its
        # next step sees them, and following each at once threw a light box off its way.
        ahead = wp.vec3(0.0)
        for k in range(4):
            ahead += w[k] * network_moves(b, ids[k])
        if about != one:
            ahead = -ahead
        change = resist(n, along, across, ahead)
        if b.stiffness[about] == 0.0:
            part += push(arm, change)
        elif second >= 0 and b.stiffness[wp.max(second, 0)] == 0.0:
            add_part(b, second, second, push(wp.vec3(wp.vec3d(middle) - b.c_at[second]), -change))
    return about, beside, part


@wp.func
def add_contact(b: Bodies, ids: wp.vec4i, w: wp.vec4, two: bool, separation: wp.vec3,
                x: wp.array[wp.vec3], current: wp.array[wp.vec3], radius: float, stiffness: float, friction: float,
                epsilon: float):
    about, beside, part = contact_part(b, ids, w, two, separation, x, current, radius, stiffness, friction, epsilon)
    if about >= 0:
        add_part(b, about, beside, part)


@wp.func
def add_side_by_side(b: Bodies, about: int, beside: int, part: Part):
    """add_contact for 32 threads side by side, those with nothing to add (about -1) included. All of them have to come here."""
    if any_beside(about >= 0):
        row, units = int(-1), Units()
        if about >= 0:
            row, units = about * b.mass.shape[0] + beside, in_units(b, about, beside, part)
        add_by_row(row, units, b.sums, b.touch)


@wp.func
def collect_point(b: Bodies, tid: int, x: wp.array[wp.vec3], current: wp.array[wp.vec3], gradient: wp.array[wp.vec3],
                  points: wp.array2d[wp.vec3], shift: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3], body_radius: float,
                  body_stiffness: float, friction: float, table: FrictionTable, epsilon: float):
    """What one of the bodies' points adds. All 32 threads side by side have to come here."""
    some = tid < b.local.shape[0]
    row, net = int(-1), Six()
    if some:
        k = b.owner[b.index[tid]]
        some = k < 0 or not led(b, wp.max(k, 0))
    if some:
        i = b.index[tid]
        body = wp.max(b.owner[i], 0)
        part = Part()
        soft = b.point.shape[0] > 0 and b.point[tid] > 0.0
        force = gradient[i]
        arm = wp.vec3(wp.vec3d(x[i]) - b.c_at[body])
        k_all = wp.max(body_stiffness, b.stiffness[body])
        given = body_stiffness  # that the gradient has already
        if b.stiffness[body] > 0.0:  # a hard body's points have no mass, and there it leaves obstacles out (vertex_gradient)
            given = 0.0
        for shape in range(points.shape[1]):
            n = normals[i, shape]
            gap = wp.dot(x[i] - points[i, shape], n)
            _, load = contact_potential(gap, body_radius, k_all)
            if load > 0.0:
                mu = friction
                if table.pairs.shape[0] > 0:
                    mu = table.pairs[table.ids[i], table.obstacles[shape]]
                slip = x[i] - current[i] - shift[i, shape]
                _, more = contact_potential(gap, body_radius, k_all - given)
                force += slip_force(slip, n, mu * more, epsilon) - more * n
                along, across = 2.0 * k_all * (body_radius - gap) / body_radius, grip(slip, n, mu * load, epsilon)
                part += resistance(arm, n, along, across)
                if b.own.shape[0] > 0:
                    force += resist(n, along, across, network_moves(b, i))
        if b.own.shape[0] > 0:
            force += b.point[tid] * b.own[i]
        if soft:
            torque = wp.cross(arm, force)
            row = body * LANES + (tid // 32) % LANES
            for k in range(3):
                net[k] = whole(force[k], b.unit[body][0])
                net[3 + k] = whole(torque[k], b.unit[body][0])
        else:
            part += push(arm, force)
        if b.owner[i] >= 0 and (not soft or part[6] != 0.0):
            add_part(b, body, body, part)
    if tid // 32 * 32 < b.point.shape[0]:
        add_net(row, net, b.net)


@wp.kernel(module="unique", grid_stride=False, module_options={"enable_backward": False})
def _collect(
    b: Bodies, x: wp.array[wp.vec3], current: wp.array[wp.vec3], gradient: wp.array[wp.vec3],
    points: wp.array2d[wp.vec3], shift: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3],
    body_radius: float, body_stiffness: float,
    faces: wp.array2d[wp.int32], edges: wp.array2d[wp.int32],
    vertices: wp.array[wp.int32], face_ids: wp.array[wp.int32], edge_a: wp.array[wp.int32], edge_b: wp.array[wp.int32],
    radius: float, stiffness: float, friction: float, table: FrictionTable, epsilon: float, edge_epsilon: float,
    pair_counts: wp.array[int], drift: wp.array[wp.int32], bucket_ends: wp.array[wp.int32], bucket_radius: float,
    stride: int,
):
    """Forces and matrices of all contacts of all bodies."""
    tid = wp.tid()
    collect_point(b, tid, x, current, gradient, points, shift, normals, body_radius, body_stiffness, friction, table, epsilon)
    count = vertices.shape[0]
    if pair_counts.shape[0] > 0:
        count = int(pair_counts[0])
    count = _contact_bucket_limit(drift, bucket_ends, bucket_radius, radius, 0, count)
    for pair in range(tid, count, stride):
        face = int(face_ids[pair])
        ids = wp.vec4i(int(vertices[pair]), faces[face, 0], faces[face, 1], faces[face, 2])
        if b.owner[ids[0]] == b.owner[ids[1]] or unread(b, b.owner[ids[0]], b.owner[ids[3]]):  # also what belongs to no body
            continue
        hit, separation, bary = _vt_cull_and_closest(x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], radius)
        if hit:
            add_contact(b, ids, wp.vec4(1.0, -bary[0], -bary[1], -bary[2]), False, separation, x, current, radius,
                        stiffness, pair_friction(friction, table, ids), epsilon)
    count = edge_a.shape[0]
    if pair_counts.shape[0] > 0:
        count = int(pair_counts[1])
    count = _contact_bucket_limit(drift, bucket_ends, bucket_radius, radius, 1, count)
    for pair in range(tid, count, stride):
        e, f = int(edge_a[pair]), int(edge_b[pair])
        ids = wp.vec4i(edges[e, 0], edges[e, 1], edges[f, 0], edges[f, 1])
        if b.owner[ids[0]] == b.owner[ids[2]] or unread(b, b.owner[ids[0]], b.owner[ids[3]]):
            continue
        hit, separation, st = _ee_cull_and_closest(x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], radius, edge_epsilon)
        if hit:
            add_contact(b, ids, wp.vec4(1.0 - st[0], st[0], st[1] - 1.0, -st[1]), True, separation, x, current,
                        radius, stiffness, pair_friction(friction, table, ids), epsilon)


@wp.func
def warp_end(count: int):
    """count rounded up to whole groups of 32 threads."""
    return (count + 31) // 32 * 32


@wp.kernel(module="unique", grid_stride=False, module_options={"enable_backward": False})
def _collect_many(
    b: Bodies, x: wp.array[wp.vec3], current: wp.array[wp.vec3], gradient: wp.array[wp.vec3],
    points: wp.array2d[wp.vec3], shift: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3],
    body_radius: float, body_stiffness: float,
    faces: wp.array2d[wp.int32], edges: wp.array2d[wp.int32],
    vertices: wp.array[wp.int32], face_ids: wp.array[wp.int32], edge_a: wp.array[wp.int32], edge_b: wp.array[wp.int32],
    radius: float, stiffness: float, friction: float, table: FrictionTable, epsilon: float, edge_epsilon: float,
    pair_counts: wp.array[int], drift: wp.array[wp.int32], bucket_ends: wp.array[wp.int32], bucket_radius: float,
    stride: int,
):
    """_collect for large scenes, to the same bits. There thousands of pairs touch at once and nearly all add to a few rows, so
    the 32 threads side by side add among themselves first, as for the points."""
    tid = wp.tid()
    collect_point(b, tid, x, current, gradient, points, shift, normals, body_radius, body_stiffness, friction, table, epsilon)
    count = vertices.shape[0]
    if pair_counts.shape[0] > 0:
        count = int(pair_counts[0])
    count = _contact_bucket_limit(drift, bucket_ends, bucket_radius, radius, 0, count)
    # Up to a multiple of 32, so that the threads side by side all go round equally often.
    for pair in range(tid, warp_end(count), stride):
        about, beside, part = int(-1), int(-1), Part()
        if pair < count:
            face = int(face_ids[pair])
            ids = wp.vec4i(int(vertices[pair]), faces[face, 0], faces[face, 1], faces[face, 2])
            if b.owner[ids[0]] != b.owner[ids[1]] and not unread(b, b.owner[ids[0]], b.owner[ids[3]]):
                hit, separation, bary = _vt_cull_and_closest(x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], radius)
                if hit:
                    about, beside, part = contact_part(b, ids, wp.vec4(1.0, -bary[0], -bary[1], -bary[2]), False, separation, x, current,
                                                       radius, stiffness, pair_friction(friction, table, ids), epsilon)
        add_side_by_side(b, about, beside, part)
    count = edge_a.shape[0]
    if pair_counts.shape[0] > 0:
        count = int(pair_counts[1])
    count = _contact_bucket_limit(drift, bucket_ends, bucket_radius, radius, 1, count)
    for pair in range(tid, warp_end(count), stride):
        about, beside, part = int(-1), int(-1), Part()
        if pair < count:
            e, f = int(edge_a[pair]), int(edge_b[pair])
            ids = wp.vec4i(edges[e, 0], edges[e, 1], edges[f, 0], edges[f, 1])
            if b.owner[ids[0]] != b.owner[ids[2]] and not unread(b, b.owner[ids[0]], b.owner[ids[3]]):
                hit, separation, st = _ee_cull_and_closest(x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], radius, edge_epsilon)
                if hit:
                    about, beside, part = contact_part(b, ids, wp.vec4(1.0 - st[0], st[0], st[1] - 1.0, -st[1]), True, separation, x,
                                                       current, radius, stiffness, pair_friction(friction, table, ids), epsilon)
        add_side_by_side(b, about, beside, part)


_SOLVE = r"""
    // Only the first `some` of the `count` bodies take part. keep: their rows stay as they are.
    // Returns for how many bodies the thread that calls has the new step: 0 for its own, -1 for none. On the
    // CPU threads run one after the other, and the last one does all the work.
    // Conjugate gradients on six numbers for each body, with each body's own 6x6 matrix, factored, as
    // preconditioner. Without two bodies that touch it is done at once. One thread for each body on the
    // GPU, all in one group, so that sums are added in a fixed order. In single precision, which the GPU does
    // 60 times faster: this only finds the way to go, and the next iteration measures anew what is left.
    typedef float real;
    // What is left of the way is momentum that is lost. Many pieces side by side pass it on to each other, so a run
    // with things that break (group) goes on for longer.
    const bool close = group.shape[0] > 0;
    const int LIMIT = close ? 400 : 40;
    const real SHARE = close ? 1.0e-10f : 1.0e-6f;    // of the energy at stake that may be left: 1e-3 of the way
    const real NEAR = 1.0e-8f;     // m: bodies this close to their places, on average, are there
    auto pre = [&](const auto* u, const real* r, real* z) {  // u^T u z = r
        int d[6]; for (int i = 0, a = 0; i < 6; ++i) { d[i] = a - i; a += 6 - i; }  // u[i][j] at d[i] + j
        for (int i = 0; i < 6; ++i) { real s = r[i]; for (int m = 0; m < i; ++m) s -= u[d[m] + i] * z[m]; z[i] = s / u[d[i] + i]; }
        for (int i = 5; i >= 0; --i) { real s = z[i]; for (int m = i + 1; m < 6; ++m) s -= u[d[i] + m] * z[m]; z[i] = s / u[d[i] + i]; }
    };
    auto beside = [&](int k, int o, real* c) {  // how body k feels body o move
        const int a = k < o ? k : o, b = k < o ? o : k;
        const wp::int64* from = sums.data + 27 * (a * count + b) + 6;
        const real UNIT = 1.0f / wp::min(unit.data[a][1], unit.data[b][1]);
        real m[6][6], t[6][6];
        for (int i = 0; i < 6; ++i) for (int j = i; j < 6; ++j) m[i][j] = m[j][i] = UNIT * (real)*from++;
        // The second one's centre is `far` from the first one's: -m [1, -far x; 0, 1].
        const real far[3] = {(real)(at.data[a][0] - at.data[b][0]), (real)(at.data[a][1] - at.data[b][1]), (real)(at.data[a][2] - at.data[b][2])};
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j < 3; ++j) t[i][j] = -m[i][j];
            t[i][3] = m[i][1] * far[2] - m[i][2] * far[1] - m[i][3];
            t[i][4] = m[i][2] * far[0] - m[i][0] * far[2] - m[i][4];
            t[i][5] = m[i][0] * far[1] - m[i][1] * far[0] - m[i][5];
        }
        for (int i = 0; i < 6; ++i) for (int j = 0; j < 6; ++j) c[6 * i + j] = k < o ? t[i][j] : t[j][i];
    };
    auto touches = [&](int k, int o) { return o != k && touch.data[(k < o) ? k * count + o : o * count + k] != 0; };
    auto own = [&](const auto* u, const real* p, real* q) {  // u^T u p
        real t[6];
        int a = 0;
        for (int i = 0; i < 6; ++i) { t[i] = 0.0f; for (int j = i; j < 6; ++j) t[i] += u[a++] * p[j]; }
        for (int j = 0; j < 6; ++j) q[j] = 0.0f;
        a = 0;
        for (int i = 0; i < 6; ++i) for (int j = i; j < 6; ++j) q[j] += u[a++] * t[i];
    };
    auto add = [&](const real* c, const real* p, real* q) {
        for (int i = 0; i < 6; ++i) for (int j = 0; j < 6; ++j) q[i] += c[6 * i + j] * p[j];
    };
    auto forget = [&](int k) {  // the rows of body k, for the next iteration
        for (int o = k; o < count; ++o) if (touch.data[k * count + o]) {
            for (int i = 0; i < 27; ++i) sums.data[27 * (k * count + o) + i] = 0;
            touch.data[k * count + o] = 0;
        }
    };
#if defined(__CUDA_ARCH__)
    __shared__ real p[6 * 128], s[128];
    __shared__ int any;
    const int k = threadIdx.x;
    const bool on = k < some;
    int top = 64;
    while (top >= some && top > 0) top >>= 1;  // the others only have zeros to add
    auto total = [&](real v) {
        s[k] = v;
        __syncthreads();
        for (int h = top; h > 0; h >>= 1) { if (k < h) s[k] += s[k + h]; __syncthreads(); }
        real t = s[0];
        __syncthreads();
        return t;
    };
    const int KEPT = 24;  // of the bodies that one touches, for so many the matrix is kept, for more it is worked out each time
    real u[21], r[6], x[6], z[6], q[6], c[36 * KEPT];
    int near = 0;
    unsigned char next_to[128];
    if (k == 0) any = 0;
    __syncthreads();
    if (on) {
        for (int i = 0; i < 21; ++i) u[i] = (real)factor.data[21 * k + i];
        for (int i = 0; i < 6; ++i) { r[i] = (real)right.data[6 * k + i]; x[i] = 0.0f; }
        for (int o = 0; o < some; ++o) if (touches(k, o)) {
            any = 1;
            if (near < KEPT) beside(k, o, c + 36 * near);
            next_to[near++] = o;
        }
        pre(u, r, z);
    }
    __syncthreads();
    if (close && !keep) {  // each body gets the smallest number of those that hang together by touch
        __shared__ int name[128], more;
        name[k] = on ? group.data[k] : 0;
        __syncthreads();
        for (bool go = true; go;) {
            int least = name[k];
            for (int o = 0; on && o < some; ++o) if (touches(k, o)) least = wp::min(least, name[o]);
            __syncthreads();
            if (k == 0) more = 0;
            __syncthreads();
            if (least < name[k]) { name[k] = least; more = 1; }
            __syncthreads();
            go = more != 0;
            __syncthreads();
        }
        if (on) group.data[k] = name[k];
    }
    const bool joined = any != 0 && !back;
    __syncthreads();
    if (!joined) {
        if (on && !keep) forget(k);
        if (on) for (int i = 0; i < 6; ++i) step.data[6 * k + i] = z[i];
        return 0;
    }
    if (on) for (int i = 0; i < 6; ++i) p[6 * k + i] = z[i];
    auto dot = [&](const real* a, const real* b) {
        real v = 0.0f;
        if (on) for (int i = 0; i < 6; ++i) v += a[i] * b[i];
        return total(v);
    };
    real rz = dot(r, z);
    const real enough = wp::max(rz * SHARE, NEAR * NEAR * total(on ? (real)(mass.data[k] * rate) : 0.0f));
    for (int it = 0; it < LIMIT && rz > enough; ++it) {
        if (on) {
            own(u, p + 6 * k, q);
            for (int a = 0; a < near && a < KEPT; ++a) add(c + 36 * a, p + 6 * next_to[a], q);
            for (int a = KEPT; a < near; ++a) { real m[36]; beside(k, next_to[a], m); add(m, p + 6 * next_to[a], q); }
        }
        __syncthreads();
        const real a = rz / dot(on ? p + 6 * k : z, q);
        if (on) { for (int i = 0; i < 6; ++i) { x[i] += a * p[6 * k + i]; r[i] -= a * q[i]; } pre(u, r, z); }
        const real next = dot(r, z), b = next / rz;
        rz = next;
        if (on) for (int i = 0; i < 6; ++i) p[6 * k + i] = z[i] + b * p[6 * k + i];
        __syncthreads();
    }
    __syncthreads();
    if (on && !keep) forget(k);
    if (on) {
        for (int i = 0; i < 6; ++i) step.data[6 * k + i] = x[i];
    }
    return 0;
#else
    if (tid != 127) return -1;  // the last one, after all bodies have their matrix
    real p[768], r[768], x[768], z[768], q[768];
    const int n = 6 * some;
    bool joined = false;
    for (int k = 0; k < some; ++k) {
        for (int i = 0; i < 6; ++i) { r[6 * k + i] = (real)right.data[6 * k + i]; x[6 * k + i] = 0.0f; }
        pre(factor.data + 21 * k, r + 6 * k, z + 6 * k);
        for (int o = k + 1; o < some; ++o) joined = joined || touch.data[k * count + o];
    }
    for (bool go = close && !keep; go;) {
        go = false;
        for (int k = 0; k < some; ++k) for (int o = 0; o < some; ++o)
            if (touches(k, o) && group.data[o] < group.data[k]) { group.data[k] = group.data[o]; go = true; }
    }
    if (!joined || back) {
        for (int i = 0; i < n; ++i) step.data[i] = z[i];
        for (int k = 0; k < some && !keep; ++k) forget(k);
        return some;
    }
    real rz = 0.0f;
    for (int i = 0; i < n; ++i) { p[i] = z[i]; rz += r[i] * z[i]; }
    real heavy = 0.0f;
    for (int k = 0; k < some; ++k) heavy += (real)(mass.data[k] * rate);
    const real enough = wp::max(rz * SHARE, NEAR * NEAR * heavy);
    for (int it = 0; it < LIMIT && rz > enough; ++it) {
        real pq = 0.0, next = 0.0f;
        for (int k = 0; k < some; ++k) {
            own(factor.data + 21 * k, p + 6 * k, q + 6 * k);
            for (int o = 0; o < some; ++o) if (touches(k, o)) { real c[36]; beside(k, o, c); add(c, p + 6 * o, q + 6 * k); }
        }
        for (int i = 0; i < n; ++i) pq += p[i] * q[i];
        for (int i = 0; i < n; ++i) { x[i] += rz / pq * p[i]; r[i] -= rz / pq * q[i]; }
        for (int k = 0; k < some; ++k) pre(factor.data + 21 * k, r + 6 * k, z + 6 * k);
        for (int i = 0; i < n; ++i) next += r[i] * z[i];
        for (int i = 0; i < n; ++i) p[i] = z[i] + next / rz * p[i];
        rz = next;
    }
    for (int i = 0; i < n; ++i) step.data[i] = x[i];
    for (int k = 0; k < some && !keep; ++k) forget(k);
    return some;
#endif
"""


@wp.func_native(_SOLVE)
def _together(tid: wp.int32, count: wp.int32, some: wp.int32, keep: wp.int32, back: wp.int32, factor: wp.array2d[wp.float32], right: wp.array2d[wp.float64],
              sums: wp.array2d[wp.int64], unit: wp.array[wp.vec2], touch: wp.array[wp.int32], at: wp.array[wp.vec3d], mass: wp.array[wp.float64], rate: wp.float64,
              group: wp.array[wp.int32], step: wp.array2d[wp.float64]) -> wp.int32: ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
    __shared__ float s[128];
    const int k = threadIdx.x;
    s[k] = mine;
    __syncthreads();
    for (int h = 64; h > 0; h >>= 1) if (h < count) { if (k < h) s[k] = wp::max(s[k], s[k + h]); __syncthreads(); }
    mine = s[0];
    __syncthreads();
#endif
    return mine;
""")
def _largest(mine: wp.float32, count: wp.int32) -> wp.float32: ...


@wp.func
def longest(b: Bodies, i: int):
    """At most how far the step moves any point of a soft object, 0 for a hard one."""
    if b.reach[i] == 0.0:
        return 0.0
    return (wp.length(wp.vec3(float(b.step[i, 0]), float(b.step[i, 1]), float(b.step[i, 2])))
            + wp.length(wp.vec3(float(b.step[i, 3]), float(b.step[i, 4]), float(b.step[i, 5]))) * b.reach[i])


@wp.func
def set_part(b: Bodies, i: int, part: float):
    """The hard bodies' step, given that the soft objects only go a part of theirs: on the straight line between
    the steps for none and for all of it."""
    if i < b.alone.shape[0]:
        for k in range(6):
            b.step[i, k] = b.alone[i, k] + wp.float64(part) * (b.step[i, k] - b.alone[i, k])


@wp.kernel(module="unique", grid_stride=False, module_options={"enable_backward": False})
def _newton(b: Bodies, dt: wp.float64, orders: wp.array[int], tolerance: float):
    """The bodies' step to where forces and inertia balance, if the soft points stayed where they are. Always
    MOST threads in one group."""
    i = wp.tid()
    count = b.mass.shape[0]
    if i < count:
        rate = wp.float64(1.0) / (dt * dt)
        held = b.held[i] != 0
        if held:  # nothing moves it off its way, and others feel it go
            rate *= wp.float64(1.0e9)
        h = wp.spatial_matrix()  # single precision will do: what is left is measured anew in the next iteration
        hard = b.mass[i] > wp.float64(0.0)
        if hard:
            c, q = centre_now(b, i), turn_now(b, i)
            t = way(q, b.q_free[i])
            r_free = wp.quat_to_matrix(b.q_free[i])
            world = r_free * b.inertia[i] * wp.transpose(r_free)
            inverse = left_inverse(t)
            turn = wp.transpose(inverse) * (world * t) * rate
            turn_h = wp.transpose(inverse) * world * inverse * rate
            push = b.mass[i] * rate * (c - b.c_free[i])
            for k in range(3):
                b.right[i, k] = -push[k]
                b.right[i, 3 + k] = -turn[k]
                h[k, k] = float(b.mass[i] * rate)
                for m in range(k, 3):
                    h[3 + k, 3 + m] = float(turn_h[k, m])
            b.c_from[i] = c
            b.q_from[i] = q
            b.share[i] = 1.0
            if orders[0] != 0:  # the guard keeps this point (guard.py)
                b.c_best[i] = c
                b.q_best[i] = q
        else:
            own_stiff, own_newton = 1.0 / b.unit[i][1], wp.float64(1.0 / b.unit[i][0])
            for k in range(6):
                net = wp.int64(0)
                for lane in range(LANES):
                    net += b.net[i * LANES + lane, k]
                    b.net[i * LANES + lane, k] = wp.int64(0)
                b.right[i, k] = -wp.float64(net) * own_newton
                if wp.abs(float(net)) > _FULL:
                    b.full[i] = 1
            slot = int(0)
            for r in range(3):
                for k in range(r, 3):
                    h[r, k] = float(b.inert[i, slot]) * own_stiff
                    slot += 1
                for k in range(3):
                    h[r, 3 + k] = float(b.inert[i, slot]) * own_stiff
                    slot += 1
            for r in range(3):
                for k in range(r, 3):
                    h[3 + r, 3 + k] = float(b.inert[i, slot]) * own_stiff
                    slot += 1
        for o in range(count):
            row = wp.min(i, o) * count + wp.max(i, o)
            if held or b.touch[row] == 0:
                continue
            per = units_of(b, i, o)
            stiff, newton = 1.0 / per[1], wp.float64(1.0 / per[0])  # exact, and far faster than to divide each number
            k3, u, w = wp.mat33(), wp.mat33(), wp.mat33()  # the matrix [k3, u; u^T, w]
            slot = int(6)
            for r in range(3):
                for k in range(r, 3):
                    k3[r, k] = float(b.sums[row, slot]) * stiff
                    k3[k, r] = k3[r, k]
                    slot += 1
                for k in range(3):
                    u[r, k] = float(b.sums[row, slot]) * stiff
                    slot += 1
            for r in range(3):
                for k in range(r, 3):
                    w[r, k] = float(b.sums[row, slot]) * stiff
                    w[k, r] = w[r, k]
                    slot += 1
            f = wp.vec3d(wp.float64(b.sums[row, 0]), wp.float64(b.sums[row, 1]), wp.float64(b.sums[row, 2])) * newton
            t = wp.vec3d(wp.float64(b.sums[row, 3]), wp.float64(b.sums[row, 4]), wp.float64(b.sums[row, 5])) * newton
            # No number of such a matrix is larger than the largest on its diagonal.
            slope = wp.max(wp.max(wp.get_diag(k3)), wp.max(wp.get_diag(w)))
            pull = wp.max(wp.max(wp.abs(wp.vec3(f))), wp.max(wp.abs(wp.vec3(t))))
            if slope > _FULL * stiff or pull > _FULL * float(newton):
                b.full[i] = 1
            if o < i:  # the opposite force, and all of it about this body's centre
                far = b.c_at[o] - b.c_at[i]
                t = -t - wp.cross(far, f)
                f = -f
                across = wp.skew(wp.vec3(far))
                there = u - k3 * across
                w = w + across * there - wp.transpose(u) * across
                u = there
            for r in range(3):
                for k in range(3):
                    if k >= r:
                        h[r, k] += k3[r, k]
                        h[3 + r, 3 + k] += w[r, k]
                    h[r, 3 + k] += u[r, k]
            for k in range(3):
                b.right[i, k] -= f[k]
                b.right[i, 3 + k] -= t[k]
        if b.group.shape[0] > 0 and b.group[i] != i:  # goes with its object
            for k in range(6):
                b.right[i, k] = wp.float64(0.0)
        d = rail(b, i)
        if hard and not held and wp.length_sq(d) > wp.float64(0.0):
            force = d[0] * b.right[i, 0] + d[1] * b.right[i, 1] + d[2] * b.right[i, 2] + b.rails[i, 8]
            along = wp.float64(b.tie[i])
            for r in range(3):
                for k in range(3):
                    along += d[r] * d[k] * wp.float64(h[wp.min(r, k), wp.max(r, k)])
            here = travel(b, i, b.c_from[i])
            limit = b.rails[i, 7]
            if limit > wp.float64(0.0):  # what drives it at a speed, as strongly as it can
                gain = wp.float64(DRIVE) * b.mass[i] * rate
                left_to_go = b.rails[i, 6] * dt - (here - travel(b, i, b.c[i]))
                # What it pulls with at the end of this move, not at its start: a clamped pull has no stiffness, and
                # from the start it went all the way forwards in one iteration and all the way back in the next.
                drive = gain * (along * left_to_go - force) / (along + gain)
                if wp.abs(drive) < limit:
                    along += gain
                    force += gain * left_to_go
                else:
                    force += wp.clamp(drive, -limit, limit)
            if here >= b.rails[i, 9] and force > wp.float64(0.0):
                force = wp.float64(0.0)
            firm = wp.float64(ACROSS) * along
            for r in range(3):
                b.right[i, r] = force * d[r]
                b.right[i, 3 + r] = wp.float64(0.0)
                for k in range(3):
                    if k >= r:
                        h[r, k] = float((along - firm) * d[r] * d[k])
                        h[3 + r, 3 + k] = 0.0
                    h[r, 3 + k] = 0.0
                h[r, r] += float(firm)
                h[3 + r, 3 + r] = float(wp.float64(ACROSS) * (wp.trace(b.inertia[i]) * rate + along * wp.trace(b.inertia[i]) / b.mass[i]))
        if hard and not held and b.carries.shape[0] > 0 and b.carries[i] != 0:
            left = wp.length(wp.vec3d(b.right[i, 0], b.right[i, 1], b.right[i, 2]))
            left += wp.length(wp.vec3d(b.right[i, 3], b.right[i, 4], b.right[i, 5])) / wp.sqrt(wp.float64(0.5) * wp.trace(b.inertia[i]) / b.mass[i])
            wp.atomic_max(b.worst, 0, float(left))
        if hard and not held and tolerance > 0.0:
            # As for a point (guard.py), a torque as the force at its radius of gyration, but HARD of the tolerance:
            # what is left pushes the whole body the same way in every step, and an iteration more is all it takes.
            force = wp.length(wp.vec3d(b.right[i, 0], b.right[i, 1], b.right[i, 2]))
            torque = wp.length(wp.vec3d(b.right[i, 3], b.right[i, 4], b.right[i, 5]))
            gyration = wp.sqrt(wp.float64(0.5) * wp.trace(b.inertia[i]) / b.mass[i])
            if force + torque / gyration > wp.float64(tolerance * HARD * 9.81) * b.mass[i]:
                orders[3] = 0
        # Cholesky, h = u^T u, in the upper triangle.
        slot = 0
        for k in range(6):
            p = h[k, k]
            for m in range(k):
                p -= h[m, k] * h[m, k]
            p = wp.sqrt(wp.max(p, 1.0e-30))
            h[k, k] = p
            b.factor[i, slot] = p
            slot += 1
            for m in range(k + 1, 6):
                s = h[k, m]
                for j in range(k):
                    s -= h[j, k] * h[j, m]
                h[k, m] = s / p
                b.factor[i, slot] = s / p
                slot += 1
    if b.cluster.shape[0] > 0 and i < count:  # -1: something else than free bodies acts on it
        b.cluster[i] = i
        if b.held[i] != 0 or b.mass[i] <= wp.float64(0.0) or wp.length_sq(rail(b, i)) > wp.float64(0.0):
            b.cluster[i] = -1
        for k in range(6, 27):  # only what is no free body adds resistance to a body's own row (contact_part, collect_point)
            if b.sums[i * count + i, k] != wp.int64(0):
                b.cluster[i] = -1
    if b.alone.shape[0] > 0 and b.alone.shape[0] < count:
        _together(i, count, b.alone.shape[0], 1, orders[1], b.factor, b.right, b.sums, b.unit, b.touch, b.c_at, b.mass,
                  wp.float64(1.0) / (dt * dt), b.cluster, b.alone)
    done = _together(i, count, count, 0, orders[1], b.factor, b.right, b.sums, b.unit, b.touch, b.c_at, b.mass,
              wp.float64(1.0) / (dt * dt), b.cluster, b.step)
    if b.rails.shape[0] > 0:
        first, last = int(i), int(wp.min(i + 1, b.rails.shape[0]))
        if done > 0:
            first, last = 0, b.rails.shape[0]
        for k in range(first, last):
            along_rail(b, k, b.step)
            if k < b.alone.shape[0]:
                along_rail(b, k, b.alone)
    if b.part.shape[0] > 0:
        longest_way = float(0.0)
        if done > 0:
            for k in range(done):
                longest_way = wp.max(longest_way, longest(b, k))
        else:
            if i < count:
                longest_way = longest(b, i)
            longest_way = _largest(longest_way, count)
        part = wp.min(1.0, b.most[0] / wp.max(longest_way, 1.0e-15))
        if orders[1] != 0:
            part = 0.0
        elif done == 0 and i < count:
            set_part(b, i, part)
        for k in range(done):
            set_part(b, k, part)
        if i == 0 or done > 0:
            b.part[0] = part
    if i < count and b.mass[wp.min(i, count - 1)] > wp.float64(0.0):
        if orders[1] != 0:  # the guard goes back
            head_for(b, i, b.c_best[i], b.q_best[i])
        elif done == 0:
            set_goal(b, i)
    for k in range(done):
        if b.mass[k] > wp.float64(0.0):
            set_goal(b, k)


@wp.func
def allowed(share: float, d: wp.vec3, offset: wp.vec3, radius: float):
    """The share of its way d that a point may go which is `offset` from where the contact pairs were looked for: at most the given
    one, and not beyond `radius` from there."""
    a = wp.dot(d, d)
    if a > 0.0 and wp.length(offset + share * d) > radius:
        h = wp.dot(offset, d)
        c = wp.dot(offset, offset) - radius * radius
        disc = wp.sqrt(wp.max(h * h - a * c, 0.0))
        root = float(0.0)
        if h >= 0.0:
            root = -c / wp.max(h + disc, 1.0e-30)
        else:
            root = (disc - h) / a
        return wp.min(share, wp.clamp(root, 0.0, 1.0))
    return share


@wp.kernel
def _allow(b: Bodies, reference: wp.array[wp.vec3], current: wp.array[wp.vec3],
           displacement: wp.array[wp.vec3], fractions: wp.array[float], radius: float):
    """The smallest share of its way that any point of a body may go: past no other surface, and not beyond the
    distance for which the contact pairs are known."""
    i = b.index[wp.tid()]
    wp.atomic_min(b.share, b.owner[i], allowed(fractions[i], displacement[i], current[i] - reference[i], radius))


@wp.kernel
def _rest_of_way(b: Bodies):
    """Go on to the same place from where the limiter stopped them."""
    i = wp.tid()
    c, q, left = centre_now(b, i), turn_now(b, i), wp.float64(1.0) - wp.float64(b.share[i])
    for k in range(6):
        b.step[i, k] = b.step[i, k] * left
    b.c_from[i] = c
    b.q_from[i] = q
    set_goal(b, i)


@wp.kernel
def _finish(b: Bodies, dt: wp.float64, status: wp.array[int], flag: wp.array[int]):
    if flag.shape[0] != 0:
        if flag[0] == 0 or status[0] != status[2] or status[1] != 0:
            return
    i = wp.tid()
    c, q = centre_now(b, i), turn_now(b, i)
    t = way(q, b.q_free[i])
    r = wp.quat_to_matrix(b.q_free[i])
    b.spin[i] = b.spin[i] + wp.transpose(left_inverse(t)) * (r * (b.inertia[i] * (wp.transpose(r) * t))) / dt
    b.before[i] = b.v[i]
    b.v[i] = (c - b.c[i]) / dt
    b.c[i] = c
    b.q[i] = q


@wp.func
def ends_here(status: wp.array[int], flag: wp.array[int]):
    return flag.shape[0] == 0 or (flag[0] != 0 and status[0] == status[2] and status[1] == 0)


@wp.func
def spread(m: wp.float64, r: wp.vec3d):
    """The inertia of a point of mass m at r."""
    return m * (wp.dot(r, r) * wp.identity(n=3, dtype=wp.float64) - wp.outer(r, r))


@wp.kernel
def _have(b: Bodies, dt: wp.float64, status: wp.array[int], flag: wp.array[int]):
    """The momentum of each group of free bodies that touch each other, before the forces between them."""
    if not ends_here(status, flag):
        return
    g = wp.tid()
    p, spin, energy, short = wp.vec3d(), wp.vec3d(), wp.float64(0.0), wp.float64(0.0)
    for k in range(g, b.due.shape[0]):
        if b.cluster[k] == g:
            push = b.mass[k] * (b.c_free[k] - b.c[k]) / dt
            energy += wp.dot(push, push) / b.mass[k] + wp.dot(b.spin[k], spin_speed(b, k, b.q[k]))
            if b.share[k] < 1.0:
                short = wp.float64(1.0)
            p += push
            spin += wp.cross(b.c[k], push) + b.spin[k]
    for k in range(3):
        b.due[g, k] = p[k]
        b.due[g, 3 + k] = spin[k]
    b.due[g, 6] = energy
    b.due[g, 7] = short


@wp.kernel
def _give_back(b: Bodies, status: wp.array[int], flag: wp.array[int]):
    """Such a group has the momentum afterwards that it had. What the limiter and a solve that stopped early left out
    comes back as one motion of the whole group, which changes nothing between its bodies. Where the limiter held one
    back that could add energy: then they move more slowly against each other, so that the group has what it had."""
    if not ends_here(status, flag):
        return
    g = wp.tid()
    some, mass, middle = int(0), wp.float64(0.0), wp.vec3d()
    p, spin = wp.vec3d(b.due[g, 0], b.due[g, 1], b.due[g, 2]), wp.vec3d(b.due[g, 3], b.due[g, 4], b.due[g, 5])
    for k in range(g, b.due.shape[0]):
        if b.cluster[k] == g:
            some += 1
            mass += b.mass[k]
            middle += b.mass[k] * b.c[k]
            p -= b.mass[k] * b.v[k]
            spin -= wp.cross(b.c[k], b.mass[k] * b.v[k]) + b.spin[k]
    if some == 0:
        return
    middle = middle / mass
    inertia = wp.mat33d()
    for k in range(g, b.due.shape[0]):
        if b.cluster[k] == g:
            r = wp.quat_to_matrix(b.q[k])
            inertia += r * b.inertia[k] * wp.transpose(r) + spread(b.mass[k], b.c[k] - middle)
    lever = wp.inverse(inertia)
    speed, turning = p / mass, lever * (spin - wp.cross(middle, p))
    for k in range(g, b.due.shape[0]):
        if b.cluster[k] == g:
            r = wp.quat_to_matrix(b.q[k])
            b.v[k] = b.v[k] + speed + wp.cross(turning, b.c[k] - middle)
            b.spin[k] = b.spin[k] + r * (b.inertia[k] * (wp.transpose(r) * turning))
    if b.due[g, 7] == wp.float64(0.0):
        return
    p, spin = wp.vec3d(b.due[g, 0], b.due[g, 1], b.due[g, 2]), wp.vec3d(b.due[g, 3], b.due[g, 4], b.due[g, 5])
    spin -= wp.cross(middle, p)
    speed, turning = p / mass, lever * spin  # of all as one
    energy, least = wp.float64(0.0), wp.dot(p, p) / mass + wp.dot(spin, turning)
    for k in range(g, b.due.shape[0]):
        if b.cluster[k] == g:
            energy += b.mass[k] * wp.dot(b.v[k], b.v[k]) + wp.dot(b.spin[k], spin_speed(b, k, b.q[k]))
    if energy <= b.due[g, 6]:
        return
    part = wp.sqrt(wp.max(b.due[g, 6] - least, wp.float64(0.0)) / wp.max(energy - least, wp.float64(1.0e-300)))
    for k in range(g, b.due.shape[0]):
        if b.cluster[k] == g:
            r = wp.quat_to_matrix(b.q[k])
            whole_v, whole_spin = speed + wp.cross(turning, b.c[k] - middle), r * (b.inertia[k] * (wp.transpose(r) * turning))
            b.v[k] = whole_v + part * (b.v[k] - whole_v)
            b.spin[k] = whole_spin + part * (b.spin[k] - whole_spin)


def warps(count):
    """Threads for so many, in whole groups of 256: add_together needs all of each."""
    return (count + 255) // 256 * 256


def units(force, stiffness, reach):
    """Into how many units a newton and a N/m are divided in sums of at most this force and this stiffness, from what
    is no further than reach from the centre. Tensors with one number for each body."""
    def fit(most, finest):
        return torch.ldexp(torch.ones_like(most), (60 - torch.log2(most).ceil()).clamp(max=finest).int())

    reach = reach.double().clamp_min(1.0)  # a torque is a force times that
    return torch.stack((fit(force.double() * reach, FINEST[0]), fit(stiffness.double() * reach**2, FINEST[1])), 1).float()


class RigidBodies:
    """Bodies whose surfaces are points of the model. local: those points about their body's centre, one body's after
    the other's. owner: the body of each. Call fit() for every mesh.

    Cells of the model may have corners among these points: they hang on the body (hung.py). What such a corner
    carries of the cells' mass belongs to the body's, and the model gives the point none.

    stops: the mass that each body's contacts with hard things have to stop, its own if nothing is said."""

    def __init__(self, owner, local, mass, inertia, centre, velocity, spin, config, device, stops=None):
        wp.init()
        n = len(mass)
        if n > MOST:
            raise ValueError(f"At most {MOST} rigid bodies can move by themselves, not {n}")
        self.count, self.points = n, len(owner)
        self.owners = torch.as_tensor(owner, dtype=torch.int32, device=device)
        lead = torch.ones_like(self.owners)
        lead[1:] = (self.owners[1:] != self.owners[:-1]).int()
        double = lambda a: torch.as_tensor(a, dtype=torch.float64, device=device).clone().contiguous()
        zeros = lambda *shape, dtype=torch.float64: torch.zeros(shape, dtype=dtype, device=device)
        ahead = zeros(n, 4)
        ahead[:, 3] = 1.0
        local = double(local)
        self.config = config
        self.wholes = None  # which bodies one_whole is for, a bool for each
        self.stuck = None  # which bodies stay where they are for good, a bool for each: hold() leaves them alone
        stiffness, unit = self._firmness(double(mass if stops is None else stops), self.owners, local)
        t = dict(index=zeros(len(owner), dtype=torch.int32), unit=unit, full=zeros(n, dtype=torch.int32), lead=lead, local=local, r_to=zeros(n, 3, 3), c_to=double(centre),
                 mass=double(mass), stiffness=stiffness.float(), inertia=double(inertia), v=double(velocity),
                 spin=double(spin), before=double(velocity), held=zeros(n, dtype=torch.int32), spin_held=zeros(n, 3), step=zeros(n, 6), share=zeros(n, dtype=torch.float32),
                 sums=zeros(n * n, 27, dtype=torch.int64), c_at=double(centre),
                 touch=zeros(n * n, dtype=torch.int32), factor=zeros(n, 21, dtype=torch.float32), right=zeros(n, 6))
        t.update({k: double(centre) for k in ("c", "c_free", "c_from", "c_best", "c_held")})
        t.update({k: ahead.clone() for k in ("q", "q_free", "q_from", "q_best", "q_held")})
        self.t, self.struct, self.device = t, Bodies(), t["c"].device
        kinds = dict(dict.fromkeys(("local", "v", "spin", "before", "c", "c_free", "c_from", "c_at", "c_to", "c_best", "c_held", "spin_held"), wp.vec3d),
                     **dict.fromkeys(("q", "q_free", "q_from", "q_best", "q_held"), wp.quatd), inertia=wp.mat33d, r_to=wp.mat33d, unit=wp.vec2)
        for k, a in t.items():
            setattr(self.struct, k, from_torch(a, dtype=kinds.get(k)))
        self.none = torch.zeros(0, dtype=torch.int32, device=device)
        self.struct.point = from_torch(torch.zeros(0, device=device))
        self.struct.inert = self.struct.net = from_torch(torch.zeros((0, 21), dtype=torch.int64, device=device))
        self.struct.own = from_torch(torch.zeros((0, 3), device=device), dtype=wp.vec3)
        self.struct.alone = from_torch(torch.zeros((0, 6), dtype=torch.float64, device=device))
        self.struct.group = self.struct.carries = from_torch(self.none)
        self.struct.worst = self.struct.point
        self.struct.reach = self.struct.most = self.struct.part = from_torch(torch.zeros(0, device=device))
        self.no_vectors = torch.zeros((0, 3), device=device)
        self.struct.rails, self.struct.tie = from_torch(torch.zeros((0, 10), dtype=torch.float64, device=device)), self.struct.point
        self.struct.cluster, self.struct.due = from_torch(self.none), self.struct.alone
        self.hung = None  # cells with corners among the points
        self.no_planes = torch.zeros((0, 0, 3), device=device)

    def _firmness(self, stops, owner, local):
        """How stiff each body's contacts are, and the units of its sums."""
        config = self.config
        # A single point stops it within the contact distance r: m v^2 / 2 = k r^2 / 3.
        stiffness = 1.5 * STOPS**2 / config.body_contact_radius**2 * stops
        reach = torch.zeros_like(stops).scatter_reduce_(0, owner.long(), local.norm(dim=1), "amax")
        # A contact pressed together to nothing: its force k r, its stiffness 2 k, and that of friction at rest (grip).
        hardest = stiffness.clamp_min(max(config.body_contact_stiffness, config.cloth_contact_stiffness))
        radius = max(config.body_contact_radius, config.cloth_contact_radius)
        slides = 2 * MOST_FRICTION * radius / (config.friction_eps * config.dt)
        return stiffness, units(CONTACTS * radius * (1 + MOST_FRICTION) * hardest, CONTACTS * max(2.0, slides) * hardest, reach)

    def rearrange(self, owner, local, mass, inertia, stops, places):
        """Share the points out anew among as many bodies, in place, so that a captured graph follows: a body has come apart.
        owner, local, mass, inertia, stops: as at first. places: arrays by name of what else changes (KEPT)."""
        double = lambda a: torch.as_tensor(a, dtype=torch.float64, device=self.device)
        self.owners.copy_(torch.as_tensor(owner, dtype=torch.int32, device=self.device))
        self.t["local"].copy_(double(local))
        first = torch.full((self.count,), self.points, device=self.device).scatter_reduce_(
            0, self.owners.long(), torch.arange(self.points, device=self.device), "amin")
        self.t["lead"].copy_(first[self.owners.long()] == torch.arange(self.points, device=self.device))
        stiffness, unit = self._firmness(double(stops), self.owners, self.t["local"])
        for name, a in dict(mass=double(mass), inertia=double(inertia), stiffness=stiffness, unit=unit, **places).items():
            self.t[name].copy_(torch.as_tensor(a, device=self.device))
        self.t["owner"][self.t["index"].long()] = self.owners

    def keep_momentum(self):
        """Bodies that only touch each other lose none of their momentum, however many. Before a graph is captured."""
        self.cluster = torch.full((MOST,), -1, dtype=torch.int32, device=self.device)
        self.due = torch.zeros((self.count, 8), dtype=torch.float64, device=self.device)
        self.struct.cluster, self.struct.due = from_torch(self.cluster), from_torch(self.due)

    def one_whole(self, detector):
        """Tell the search for contacts whose points never touch each other: those of each body in `wholes`."""
        if self.wholes is None:
            return
        owner = self.t["owner"].long()
        mine = torch.where((owner >= 0) & self.wholes[owner.clamp_min(0)], owner, -1).to(torch.int32)
        ids = getattr(detector, "surface_ids", None)
        mine = mine if ids is None else mine[ids.long()]
        if getattr(detector, "wholes", None) is None:
            detector.wholes = mine.contiguous()
        else:
            detector.wholes.copy_(mine)

    KEPT = ("c", "q", "v", "spin", "before", "c_free", "q_free", "c_from", "q_from", "step", "share", "c_at", "c_to", "r_to",
            "c_best", "q_best", "held", "c_held", "q_held", "spin_held")

    def fit(self, vertices, index, tets=None):
        """For a mesh with so many vertices, spare ones included, in which the bodies' points have these numbers, or
        start at `index` if it is one. tets: its cells, if some may hang on a body.
        In the same solver the number stays the same, and with it the arrays that its graph knows."""
        if isinstance(index, int):
            index = torch.arange(index, index + self.points, device=self.device)
        if "owner" not in self.t or len(self.t["owner"]) != vertices:
            self.t["owner"] = torch.empty(vertices, dtype=torch.int32, device=self.device)
            self.struct.owner = from_torch(self.t["owner"])
        self.t["owner"].fill_(-1)
        self.t["owner"][index] = self.owners
        self.t["index"].copy_(index)
        if self.hung is not None:
            self.hung.fit(self.t["owner"], tets)
        elif tets is not None:
            from .hung import Hung

            self.hung = Hung.of(self.t["owner"], tets, self.count)
            if self.hung is not None:
                self.struct.carries, self.struct.worst = self.hung.carries_wp, self.hung.worst_wp
        if self.hung is not None:
            self.hung.mark(self.t["owner"], tets)

    def lay(self, rails, tie=None):
        """Put bodies on rails, before the first step: they then move along one direction only. rails: [bodies, 10] as in
        Bodies.rails, zeros for a body that is free. tie: the array to read Bodies.tie from, if there is one already."""
        self.t["rails"] = torch.as_tensor(rails, dtype=torch.float64, device=self.device).clone().contiguous()
        self.t["tie"] = torch.zeros(self.count, device=self.device) if tie is None else tie
        self.struct.rails, self.struct.tie = from_torch(self.t["rails"]), from_torch(self.t["tie"])

    def save(self):
        return {k: self.t[k].clone() for k in self.KEPT}

    def load(self, saved):
        for k, a in saved.items():
            self.t[k].copy_(a)

    def hold(self, goals):
        """For the next step, which bodies are held and where they are at its end. goals: for each body, or the first ones,
        whether it is held, its centre, its turn as a quaternion and its angular momentum, 11 numbers."""
        for name, a in zip(("held", "c_held", "q_held", "spin_held"), goals.split((1, 3, 4, 3), 1)):
            now = self.t[name][:len(goals)]
            a = a if name != "held" else a[:, 0]
            if self.stuck is not None:
                stuck = self.stuck[:len(goals)]
                a = torch.where(stuck if name == "held" else stuck[:, None], now, a.to(now.dtype))
            now.copy_(a)

    def launch(self, kernel, count, inputs, **options):
        with wp.ScopedStream(warp_stream(self.device), sync_enter=False, sync_exit=False):
            wp.launch(kernel, count, inputs=inputs, device=str(self.device), **options)

    def place(self, out, origin=None):
        """Write where their points are now into out, or how far that is from origin."""
        self.launch(_place, self.points, [self.struct, from_torch(self.no_vectors if origin is None else origin, dtype=wp.vec3),
                                          from_torch(out, dtype=wp.vec3)])

    def begin(self, config, targets):
        """Where the step starts looking, written into each of targets."""
        import math

        self.launch(_begin, self.count, [self.struct, config.dt, math.exp(-config.damping_rate * config.dt), config.gravity])
        if self.hung is not None:
            self.hung.begin(self.launch)
        for out in targets:
            self.place(out)

    def go_on(self):
        """Before the limiter is asked again for the same goal."""
        self.launch(_rest_of_way, self.count, [self.struct])

    def solve(self, solver, x, current, gradient, planes, pairs, pair_counts, proposal, relative=False):
        """One Newton step of all bodies. Their points' new places go into proposal, or their moves (relative)."""
        energy, config = solver.base_energy, solver.model.config
        material = solver.model.material
        body = [self.no_planes] * 3 if planes is None else [planes.collision_points, planes.collision_displacement,
                                                            planes.collision_normals]
        vec = lambda a: from_torch(a, dtype=wp.vec3)
        cap = max(len(pairs.vertex_ids), len(pairs.edge_a), self.points)
        stride = max(min(warps(cap), 84 * 4 * 64), warps(self.points)) if self.device.type == "cuda" else cap
        buckets = pairs.bucket_ends is not None and pairs.bucket_radius > 0
        friction = material.friction if material.cloth_friction is None else material.cloth_friction
        self.launch(_collect, stride, [
            self.struct, vec(x), vec(current), vec(gradient), *map(vec, body), config.body_contact_radius,
            config.body_contact_stiffness, energy.static[1], energy.static[6], from_torch(pairs.vertex_ids),
            from_torch(pairs.face_ids), from_torch(pairs.edge_a), from_torch(pairs.edge_b), config.cloth_contact_radius,
            config.cloth_contact_stiffness, friction, energy.friction_table, config.friction_eps * config.dt,
            solver.config.edge_eps, from_torch(self.none if pair_counts is None else pair_counts), energy._drift_stats_wp,
            from_torch(pairs.bucket_ends if buckets else self.none), float(pairs.bucket_radius) if buckets else 0.0,
            stride])
        if self.hung is not None:
            self.hung.hold(self.launch, self.struct, solver, x)
        self.launch(_newton, MOST, [self.struct, config.dt, solver.guard.orders_wp, solver.guard.tolerance], block_dim=MOST)
        if self.hung is not None:
            self.hung.tell(self.launch, solver.guard)
        self.place(proposal, x if relative else None)

    def follow(self, dat, reference, current, positions):
        """As far as the limiter lets every one of a body's points go."""
        vec = lambda a: from_torch(a, dtype=wp.vec3)
        self.launch(_allow, self.points, [self.struct, vec(reference), vec(current), dat._disp_wp,
                                          dat._fractions_wp, dat.radius])
        self.place(positions)

    def finish(self, dt, status=None, flag=None):
        none = from_torch(self.none)
        status, flag = none if status is None else status, none if flag is None else flag
        evens = self.struct.due.shape[0] > 0
        if evens:
            self.launch(_have, self.count, [self.struct, dt, status, flag])
        self.launch(_finish, self.count, [self.struct, dt, status, flag])
        if evens:
            self.launch(_give_back, self.count, [self.struct, status, flag])
