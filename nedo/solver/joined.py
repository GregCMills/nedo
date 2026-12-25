"""A soft object with rigid parts, moved as a whole (balance.py).

Its soft points hang on bodies (hung.py), so none of them is free to move as a whole by itself: soft points and bodies
have to go together. For the iterations without the network all of them share one row, that of the soft object. What
_collect found for its bodies is moved there, about the soft object's centre. What its parts do to each other cancels,
and the bodies' inertia is added. After the solve each body gets the step that takes it along.
"""
import warp as wp

from .rigid import Bodies, centre_now, head_for, left_inverse, set_goal, turn_now, units_of, way

wp.set_module_options({"enable_backward": False})

_ROOM = wp.constant(wp.float64(2.0 ** 58))  # units: far more than contacts add up to, and far less than an int64 holds


@wp.func
def add(b: Bodies, row: int, slot: int, value: wp.float64, unit: float):
    wp.atomic_add(b.sums, row, slot, wp.int64(wp.rint(value * wp.float64(unit))))


@wp.func
def add_about(b: Bodies, first: int, second: int, far: wp.vec3d, sign: wp.float64, f: wp.vec3d, t: wp.vec3d,
              k3: wp.mat33d, u: wp.mat33d, w: wp.mat33d):
    """Add a force, a torque and a matrix about a point to the row of two objects. far: the way to that point from the
    centre of the first."""
    across = wp.skew(far)
    there = u - k3 * across
    turned = w + across * there - wp.transpose(u) * across
    torque = t + wp.cross(far, f)
    row, per = first * b.mass.shape[0] + second, units_of(b, first, second)
    for k in range(3):
        add(b, row, k, sign * f[k], per[0])
        add(b, row, 3 + k, sign * torque[k], per[0])
    slot = int(6)
    for i in range(3):
        for j in range(i, 3):
            add(b, row, slot, k3[i, j], per[1])
            slot += 1
        for j in range(3):
            add(b, row, slot, there[i, j], per[1])
            slot += 1
    for i in range(3):
        for j in range(i, 3):
            add(b, row, slot, turned[i, j], per[1])
            slot += 1
    b.touch[row] = 1


@wp.kernel
def _gather(b: Bodies):
    """Every row in which a body of such an object takes part goes to the row of the object. Rows that are read are
    never written to by another thread: only one without such bodies is a goal."""
    one, other = wp.tid()
    count = b.mass.shape[0]
    row = one * count + other
    if other < one or b.touch[row] == 0:
        return
    first, second = b.group[one], b.group[other]
    if first == one and second == other:
        return
    per = units_of(b, one, other)
    newton, stiff = wp.float64(1.0 / per[0]), wp.float64(1.0 / per[1])
    f = wp.vec3d(wp.float64(b.sums[row, 0]), wp.float64(b.sums[row, 1]), wp.float64(b.sums[row, 2])) * newton
    t = wp.vec3d(wp.float64(b.sums[row, 3]), wp.float64(b.sums[row, 4]), wp.float64(b.sums[row, 5])) * newton
    k3, u, w = wp.mat33d(), wp.mat33d(), wp.mat33d()
    slot = int(6)
    for i in range(3):
        for j in range(i, 3):
            k3[i, j] = wp.float64(b.sums[row, slot]) * stiff
            k3[j, i] = k3[i, j]
            slot += 1
        for j in range(3):
            u[i, j] = wp.float64(b.sums[row, slot]) * stiff
            slot += 1
    for i in range(3):
        for j in range(i, 3):
            w[i, j] = wp.float64(b.sums[row, slot]) * stiff
            w[j, i] = w[i, j]
            slot += 1
    for k in range(27):
        b.sums[row, k] = wp.int64(0)
    b.touch[row] = 0
    if first == second and one != other:
        return
    if first <= second:
        add_about(b, first, second, b.c_at[one] - b.c_at[first], wp.float64(1.0), f, t, k3, u, w)
    else:  # what the other one feels
        add_about(b, second, first, b.c_at[one] - b.c_at[second], wp.float64(-1.0), f, t, k3, u, w)


@wp.kernel
def _inertia(b: Bodies, dt: wp.float64):
    """What keeps each such body on its way, as in _newton. One that is led keeps its whole object where it is."""
    i = wp.tid()
    k = b.group[i]
    if k == i:
        return
    if b.held[i] != 0:
        # All led parts of an object add theirs to one row, which has room for a few (rigid.py, _FULL). More share it.
        most = _ROOM / wp.float64(b.unit[k][1]) / wp.max(wp.float64(1.0), wp.float64(b.mass.shape[0]) / wp.float64(6.0))
        firm = most * wp.identity(3, dtype=wp.float64)
        add_about(b, k, k, wp.vec3d(), wp.float64(1.0), wp.vec3d(), wp.vec3d(), firm, wp.mat33d(), firm)
        return
    rate = wp.float64(1.0) / (dt * dt)
    c, q = centre_now(b, i), turn_now(b, i)
    t = way(q, b.q_free[i])
    r_free = wp.quat_to_matrix(b.q_free[i])
    world = r_free * b.inertia[i] * wp.transpose(r_free)
    inverse = left_inverse(t)
    add_about(b, k, k, c - b.c_at[k], wp.float64(1.0), b.mass[i] * rate * (c - b.c_free[i]),
              wp.transpose(inverse) * (world * t) * rate, b.mass[i] * rate * wp.identity(3, dtype=wp.float64),
              wp.mat33d(), wp.transpose(inverse) * world * inverse * rate)


@wp.kernel
def _along(b: Bodies):
    """Each such body goes with its object."""
    i = wp.tid()
    k = b.group[i]
    if k == i:
        return
    if b.held[i] != 0:
        head_for(b, i, b.c_held[i], b.q_held[i])
        return
    turn = wp.vec3d(b.step[k, 3], b.step[k, 4], b.step[k, 5])
    move = wp.vec3d(b.step[k, 0], b.step[k, 1], b.step[k, 2]) + wp.cross(turn, b.c_from[i] - b.c_at[k])
    for j in range(3):
        b.step[i, j] = move[j]
        b.step[i, 3 + j] = turn[j]
    set_goal(b, i)


def gather(launch, struct, rigid, count, dt):
    launch(_gather, (count, count), [struct])
    launch(_inertia, rigid, [struct, dt])


def along(launch, struct, rigid):
    launch(_along, rigid, [struct])
