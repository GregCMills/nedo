"""A skin that hangs on rigid bodies: a face with corners among a body's points (rigid.py), as a skin that goes on to
the border of a rigid part has them.

As with the cells there (hung.py) the pull of such a face is in the gradient, and what is added here is how strongly it
resists a move and a turn of the body. A skin is often stiffer than the cells under it. Without this a light body that a
skin pulls at would go too far in every iteration.

A face resists as NeDO's own law of a skin says, in the six ways in which it can deform (sheet in linear.py): two of
stretch, two of shear in its plane, and across it with its tension. A way in which it would give in more and more counts
as nothing. So nothing of it is ever negative. What a turn of the body does to the pull that is there already is left out,
as with the cells. A face with all corners on one body resists nothing. Neither does any in a step of the whole object
(balance.py), as a force between its own parts cannot hold it back.

Where a skin turns firm (energy/firm.py), what it resists beyond that law is added in the same way.
"""
import warp as wp

from ..energy.firm import far_enough, six_ways, stretched
from ..warp_utils import from_torch
from .rigid import Bodies, Part, add_part

wp.set_module_options({"enable_backward": False})


@wp.func
def one_way(part: Part, to0: wp.vec3, to1: wp.vec3, stretch: wp.vec2, turn0: wp.vec3, turn1: wp.vec3, stiffness: float):
    """Add one way in which a face deforms to a body's matrix, the last 21 numbers of a row. to0, to1: that way, for each
    axis of the face. stretch, turn0, turn1: the sums over the corners on the body of their rest gradients, and of those
    times their arms."""
    if stiffness <= 0.0:
        return part
    move = stretch[0] * to0 + stretch[1] * to1
    turn = wp.cross(turn0, to0) + wp.cross(turn1, to1)
    way = wp.spatial_vector(move, turn)
    slot = int(6)
    for i in range(6):
        for j in range(i, 6):
            part[slot] += stiffness * way[i] * way[j]
            slot += 1
    return part


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _hold_skin(b: Bodies, faces: wp.array2d[wp.int32], dm: wp.array3d[float], area: wp.array[float], own: wp.array[wp.vec3],
               x: wp.array[wp.vec3]):
    f = wp.tid()
    if area[f] == 0.0 or own[f][0] == 0.0:
        return
    ids = wp.vec3i(faces[f, 0], faces[f, 1], faces[f, 2])
    owners = wp.vec3i(b.owner[ids[0]], b.owner[ids[1]], b.owner[ids[2]])
    if (owners[0] < 0 and owners[1] < 0 and owners[2] < 0) or (owners[0] == owners[1] and owners[1] == owners[2]):
        return
    a, c = x[ids[1]] - x[ids[0]], x[ids[2]] - x[ids[0]]
    f0, f1 = a * dm[f, 0, 0] + c * dm[f, 1, 0], a * dm[f, 0, 1] + c * dm[f, 1, 1]
    if wp.length(wp.cross(f0, f1)) < 1e-6:
        return
    # The axes at rest that are at right angles now as well (as sheet in linear.py), and how far each is stretched.
    turn = 0.5 * wp.atan2(2.0 * wp.dot(f0, f1), wp.dot(f0, f0) - wp.dot(f1, f1))
    cos, sin = wp.cos(turn), wp.sin(turn)
    g0, g1 = cos * f0 + sin * f1, cos * f1 - sin * f0
    s0, s1 = wp.max(wp.length(g0), 1e-6), wp.max(wp.length(g1), 1e-6)
    u0, u1 = g0 / s0, g1 / s1
    normal, ratio = wp.cross(u0, u1), s0 * s1  # its area over that at rest
    d0 = wp.vec3(-dm[f, 0, 0] - dm[f, 1, 0], dm[f, 0, 0], dm[f, 1, 0])
    d1 = wp.vec3(-dm[f, 0, 1] - dm[f, 1, 1], dm[f, 0, 1], dm[f, 1, 1])
    d0, d1 = cos * d0 + sin * d1, cos * d1 - sin * d0
    mu, bulk = own[f][0], own[f][1]
    push = bulk * (ratio - 1.0) - mu
    k00, k11, k01 = mu + bulk * s1 * s1, mu + bulk * s0 * s0, push + bulk * ratio
    half, mean = 0.5 * (k00 - k11), 0.5 * (k00 + k11)
    most = wp.sqrt(half * half + k01 * k01)
    turn = 0.5 * wp.atan2(k01, half)
    cos, sin = wp.cos(turn), wp.sin(turn)
    times = float(0.0)
    for i in range(3):
        new = owners[i] >= 0
        for j in range(i):
            new = new and owners[j] != owners[i]
        if new:
            times += 1.0
    for i in range(3):
        k = owners[i]
        new = k >= 0
        for j in range(i):
            new = new and owners[j] != k
        if not new:
            continue
        stretch, turn0, turn1 = wp.vec2(0.0), wp.vec3(0.0), wp.vec3(0.0)
        for j in range(3):
            if owners[j] == k:
                arm = wp.vec3(wp.vec3d(x[ids[j]]) - b.c_at[k])
                stretch += wp.vec2(d0[j], d1[j])
                turn0 += d0[j] * arm
                turn1 += d1[j] * arm
        size, none = times * area[f], wp.vec3(0.0)
        part = one_way(Part(), cos * u0, sin * u1, stretch, turn0, turn1, size * (mean + most))
        part = one_way(part, -sin * u0, cos * u1, stretch, turn0, turn1, size * (mean - most))
        part = one_way(part, u1, u0, stretch, turn0, turn1, 0.5 * size * (mu - push))
        part = one_way(part, u1, -u0, stretch, turn0, turn1, 0.5 * size * (mu + push))
        part = one_way(part, normal, none, stretch, turn0, turn1, size * (mu + push * s1 / s0))
        part = one_way(part, none, normal, stretch, turn0, turn1, size * (mu + push * s0 / s1))
        add_part(b, k, k, part)


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _hold_firm(b: Bodies, faces: wp.array[wp.vec3i], inverse: wp.array[wp.mat22], law: wp.array[wp.vec3], x: wp.array[wp.vec3]):
    f = wp.tid()
    ids, d = faces[f], inverse[f]
    if law[f][0] == 0.0:
        return
    owners = wp.vec3i(b.owner[ids[0]], b.owner[ids[1]], b.owner[ids[2]])
    if (owners[0] < 0 and owners[1] < 0 and owners[2] < 0) or (owners[0] == owners[1] and owners[1] == owners[2]):
        return
    a, c = x[ids[1]] - x[ids[0]], x[ids[2]] - x[ids[0]]
    f0, f1 = a * d[0, 0] + c * d[1, 0], a * d[0, 1] + c * d[1, 1]
    if not far_enough(f0, f1, law[f]):
        return
    s = stretched(f0, f1)
    k, normal, none = six_ways(s.size, law[f]), wp.cross(s.first, s.second), wp.vec3(0.0)
    d0, d1 = wp.vec3(-d[0, 0] - d[1, 0], d[0, 0], d[1, 0]), wp.vec3(-d[0, 1] - d[1, 1], d[0, 1], d[1, 1])
    d0, d1 = s.cos * d0 + s.sin * d1, s.cos * d1 - s.sin * d0
    times = float(0.0)
    for i in range(3):
        new = owners[i] >= 0
        for j in range(i):
            new = new and owners[j] != owners[i]
        if new:
            times += 1.0
    for i in range(3):
        o = owners[i]
        new = o >= 0
        for j in range(i):
            new = new and owners[j] != o
        if not new:
            continue
        stretch, turn0, turn1 = wp.vec2(0.0), wp.vec3(0.0), wp.vec3(0.0)
        for j in range(3):
            if owners[j] == o:
                arm = wp.vec3(wp.vec3d(x[ids[j]]) - b.c_at[o])
                stretch += wp.vec2(d0[j], d1[j])
                turn0 += d0[j] * arm
                turn1 += d1[j] * arm
        part = one_way(Part(), s.first, none, stretch, turn0, turn1, times * k[0])
        part = one_way(part, none, s.second, stretch, turn0, turn1, times * k[1])
        part = one_way(part, s.second, s.first, stretch, turn0, turn1, 0.5 * times * k[2])
        part = one_way(part, s.second, -s.first, stretch, turn0, turn1, 0.5 * times * k[3])
        part = one_way(part, normal, none, stretch, turn0, turn1, times * k[4])
        part = one_way(part, none, normal, stretch, turn0, turn1, times * k[5])
        add_part(b, o, o, part)


def hold_skin(launch, struct, solver, x):
    """Add to each body's matrix, in a scene where a skin can hang on one."""
    energy = solver.base_energy
    if energy.has_hung_skin:
        _, faces, dm, area, *_ = energy.static
        launch(_hold_skin, faces.shape[0], [struct, faces, dm, area, energy.own_wp, from_torch(x, dtype=wp.vec3)])
        term = solver.energy
        while term is not None:
            if getattr(type(term), "in_matrix", None) == "firm":
                launch(_hold_firm, len(term.faces), [struct, *(from_torch(a, dtype=kind) for a, kind in term.inputs()), from_torch(x, dtype=wp.vec3)])
            term = getattr(term, "base", None)
