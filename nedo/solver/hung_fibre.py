"""Fibres of cells that hang on rigid bodies: how strongly those that are taut (energy/fibre.py) resist a move and a turn of
the body, for its Newton step. The cells' own law is added in hung.py, and why it is needed stands there. What a turn does to
the pull that is there already is left out, as with the cells.
In a step of the whole object they are left out, as a skin is: they cannot hold back what they are a part of."""
import warp as wp

from ..energy.fibre import drawn, pair_ways, taut
from ..energy.firm import rise
from ..warp_utils import from_torch
from .rigid import Bodies, Part, add_part

wp.set_module_options({"enable_backward": False})


@wp.func
def one_way(part: Part, to: wp.mat33, stretch: wp.vec3, turns: wp.mat33, stiffness: float):
    """Add one way in which a cell deforms to a body's matrix, the last 21 numbers of a row. to: that way, a column for each main
    direction. stretch, turns: the sums over the corners on the body of their rest gradients along these directions, and of
    those times their arms, in columns."""
    if stiffness <= 0.0:
        return part
    turn = wp.vec3(0.0)
    for k in range(3):
        turn += wp.cross(wp.vec3(turns[0, k], turns[1, k], turns[2, k]), wp.vec3(to[0, k], to[1, k], to[2, k]))
    way = wp.spatial_vector(to * stretch, turn)
    slot = int(6)
    for i in range(6):
        for j in range(i, 6):
            part[slot] += stiffness * way[i] * way[j]
            slot += 1
    return part


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _hold_fibres(b: Bodies, cells: wp.array[wp.int32], tets: wp.array[wp.vec4i], inverse: wp.array[wp.mat33], law: wp.array[wp.vec3],
                 x: wp.array[wp.vec3]):
    c = cells[wp.tid()]
    if c < 0 or law[c][0] <= 0.0:
        return
    ids, d = tets[c], inverse[c]
    owners = wp.vec4i(b.owner[ids[0]], b.owner[ids[1]], b.owner[ids[2]], b.owner[ids[3]])
    if owners[0] == owners[1] and owners[1] == owners[2] and owners[2] == owners[3]:
        return
    F = wp.matrix_from_cols(x[ids[1]] - x[ids[0]], x[ids[2]] - x[ids[0]], x[ids[3]] - x[ids[0]]) * d
    if not taut(F, law[c]):
        return
    s = drawn(F)
    u0 = wp.vec3(s.now[0, 0], s.now[1, 0], s.now[2, 0])
    u1 = wp.vec3(s.now[0, 1], s.now[1, 1], s.now[2, 1])
    u2 = wp.vec3(s.now[0, 2], s.now[1, 2], s.now[2, 2])
    none = wp.vec3(0.0)
    k01 = pair_ways(s.size[0], s.size[1], law[c])
    k12 = pair_ways(s.size[1], s.size[2], law[c])
    k20 = pair_ways(s.size[2], s.size[0], law[c])
    g = wp.matrix_from_rows(-(d[0] + d[1] + d[2]), d[0], d[1], d[2])
    times = float(0.0)
    for i in range(4):
        new = owners[i] >= 0
        for j in range(i):
            new = new and owners[j] != owners[i]
        if new:
            times += 1.0
    for i in range(4):
        o = owners[i]
        new = o >= 0
        for j in range(i):
            new = new and owners[j] != o
        if not new:
            continue
        stretch, turns = wp.vec3(0.0), wp.mat33(0.0)
        for j in range(4):
            if owners[j] == o:
                arm = wp.vec3(wp.vec3d(x[ids[j]]) - b.c_at[o])
                way = wp.transpose(s.rest) * wp.vec3(g[j, 0], g[j, 1], g[j, 2])
                stretch += way
                turns += wp.outer(arm, way)
        full, half = times * law[c][0], 0.5 * times
        part = one_way(Part(), wp.matrix_from_cols(u0, none, none), stretch, turns, full * rise(s.size[0], law[c][1], law[c][2]))
        part = one_way(part, wp.matrix_from_cols(none, u1, none), stretch, turns, full * rise(s.size[1], law[c][1], law[c][2]))
        part = one_way(part, wp.matrix_from_cols(none, none, u2), stretch, turns, full * rise(s.size[2], law[c][1], law[c][2]))
        part = one_way(part, wp.matrix_from_cols(u1, u0, none), stretch, turns, half * k01[0])
        part = one_way(part, wp.matrix_from_cols(u1, -u0, none), stretch, turns, half * k01[1])
        part = one_way(part, wp.matrix_from_cols(none, u2, u1), stretch, turns, half * k12[0])
        part = one_way(part, wp.matrix_from_cols(none, u2, -u1), stretch, turns, half * k12[1])
        part = one_way(part, wp.matrix_from_cols(u2, none, u0), stretch, turns, half * k20[0])
        part = one_way(part, wp.matrix_from_cols(u2, none, -u0), stretch, turns, half * k20[1])
        add_part(b, o, o, part)


def hold_fibres(launch, struct, solver, cells, count, x):
    """Add to each body's matrix, in a scene with fibres. cells: the numbers of those that hang on bodies."""
    term = solver.energy
    while term is not None:
        if getattr(type(term), "in_matrix", None) == "fibre":
            launch(_hold_fibres, count, [struct, cells, *(from_torch(a, dtype=kind) for a, kind in term.inputs()), from_torch(x, dtype=wp.vec3)])
        term = getattr(term, "base", None)
