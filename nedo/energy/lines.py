"""Ropes, threads and hair: lines of points that resist being stretched and bent, and touch things with their thickness."""

import torch
import warp as wp

from ..sums import Forces, add_force, summed, total
from ..warp_utils import from_torch, warp_stream
from .contact import contact_potential
from .kernels import FrictionTable, _contact_bucket_limit, _ee_cull_and_closest, _vt_cull_and_closest, pair_friction

wp.set_module_options({"enable_backward": False})
UNIT = wp.constant(2.0 ** 24)  # per N/m, for sums of how contacts resist
STIFFEST = wp.constant(1.0e9)  # N/m
FOLD = wp.constant(1.6)  # times how thick a line is, along it: so near to each other its own points do not touch. A half turn is pi / 2


@wp.struct
class Shape:
    """All lines, place by place: line after line, and in each its points in order."""
    points: wp.array[int]  # the vertex at each place
    at: wp.array[int]  # the place of each vertex, -1 for one on no line
    line: wp.array[int]
    along: wp.array[float]  # m from the line's beginning, at rest
    length: wp.array[float]  # of the segment that begins here, at rest
    stretch: wp.array[float]  # EA of that segment, N
    bend: wp.array[float]  # of the corner behind this place: EI over the length that belongs to it, N m
    held: wp.array[int]
    thick: wp.array[float]  # of each vertex: how much further than the contact distance a line keeps others away
    firm: wp.array[float]  # N/m, against what does not give way
    free: wp.array[wp.vec2i]  # of each place: the vertices, from one to before another, that it never touches: what it is tied to


@wp.struct
class Touching:
    """A pair of surfaces, one of them a line, pressed together."""
    force: wp.vec3  # the gradient at the first side
    resist: wp.mat33


@wp.func
def way(d: wp.vec3):
    return d / wp.max(wp.length(d), 1.0e-9)


@wp.func
def pressed(apart: wp.vec3, slip: wp.vec3, reach: float, stiffness: float, friction: float, epsilon: float):
    """apart: from the other side to this one, nearer than reach. The law is that of all contacts (contact.py)."""
    out = Touching()
    d = wp.length(apart)
    if d >= reach or d <= 0.0:
        return out
    n = apart / d
    _, load = contact_potential(d, reach, stiffness)
    across = slip - wp.dot(slip, n) * n
    s = wp.length(across)
    grip = friction * load / wp.max(s, epsilon)
    if s < epsilon:
        grip = friction * load * (2.0 - s / epsilon) / epsilon
    out.force = grip * across - load * n
    out.resist = grip * wp.identity(3, dtype=wp.float32) + (2.0 * stiffness * (reach - d) / reach - grip) * wp.outer(n, n)
    return out


@wp.func
def pair_reach(s: Shape, ids: wp.vec4i, w: wp.vec4, two: bool, radius: float):
    """How near two surfaces may come if one is a line, else 0."""
    a, b = s.at[ids[0]], s.at[ids[2]]
    if a < 0 and b < 0:
        return 0.0
    reach = radius + s.thick[ids[0]]
    if two:
        reach += s.thick[ids[2]]
    if a >= 0 and b >= 0 and s.line[a] == s.line[b]:
        apart = (w[0] * s.along[a] + w[1] * s.along[s.at[ids[1]]]) + (w[2] * s.along[b] + w[3] * s.along[s.at[ids[3]]])
        if wp.abs(apart) < FOLD * reach:
            return 0.0
    if a >= 0 and s.free[a][0] <= ids[2] and ids[2] < s.free[a][1]:
        return 0.0
    if b >= 0 and s.free[b][0] <= ids[0] and ids[0] < s.free[b][1]:
        return 0.0
    return reach


@wp.func
def pair_stiffness(s: Shape, ids: wp.vec4i, soft: float):
    a, b = s.at[ids[0]], s.at[ids[2]]
    if a >= 0 and b >= 0:
        return wp.max(soft, wp.min(s.firm[a], s.firm[b]))
    return soft


@wp.func
def touching(s: Shape, ids: wp.vec4i, w: wp.vec4, apart: wp.vec3, reach: float, x: wp.array[wp.vec3], start: wp.array[wp.vec3],
             soft: float, friction: float, epsilon: float):
    slip = wp.vec3(0.0)
    for k in range(4):
        slip += w[k] * (x[ids[k]] - start[ids[k]])
    return pressed(apart, slip, reach, pair_stiffness(s, ids, soft), friction, epsilon)


@wp.func
def push(s: Shape, ids: wp.vec4i, w: wp.vec4, two: bool, apart: wp.vec3, x: wp.array[wp.vec3], start: wp.array[wp.vec3], radius: float,
         soft: float, friction: float, epsilon: float, forces: Forces):
    reach = pair_reach(s, ids, w, two, radius)
    if wp.length(apart) < reach:
        t = touching(s, ids, w, apart, reach, x, start, soft, friction, epsilon)
        for k in range(4):
            add_force(forces, ids[k], w[k] * t.force)


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _pull(s: Shape, x: wp.array[wp.vec3], start: wp.array[wp.vec3], points: wp.array2d[wp.vec3], shift: wp.array2d[wp.vec3],
          normals: wp.array2d[wp.vec3], radius: float, friction: float, table: FrictionTable, epsilon: float, forces: Forces):
    """What each segment and each corner pulls with, and what a rigid object that no contact moves pushes a point with."""
    k = wp.tid()
    count = s.points.shape[0]
    i = s.points[k]
    if k + 1 < count and s.line[wp.min(k + 1, count - 1)] == s.line[k]:
        j = s.points[k + 1]
        d0 = x[j] - x[i]
        t0 = way(d0)
        force = s.stretch[k] / s.length[k] * (wp.length(d0) - s.length[k]) * t0
        add_force(forces, j, force)
        add_force(forces, i, -force)
        if k + 2 < count and s.line[wp.min(k + 2, count - 1)] == s.line[k]:
            m = s.points[k + 2]
            d1 = x[m] - x[j]
            t1 = way(d1)
            turn = s.bend[k] * (t1 - t0)
            first = (turn - t0 * wp.dot(t0, turn)) / wp.max(wp.length(d0), 1.0e-9)
            last = (turn - t1 * wp.dot(t1, turn)) / wp.max(wp.length(d1), 1.0e-9)
            add_force(forces, i, first)
            add_force(forces, j, -first - last)
            add_force(forces, m, last)
    if s.held[k] == 0:
        for shape in range(points.shape[1]):
            n = normals[i, shape]
            gap = wp.dot(x[i] - points[i, shape], n)
            reach = radius + s.thick[i]
            if gap < reach:
                mu = friction
                if table.pairs.shape[0] > 0:
                    mu = table.pairs[table.ids[i], table.obstacles[shape]]
                add_force(forces, i, beside(s, k, n, gap, reach, x[i] - start[i] - shift[i, shape], s.firm[k], mu, epsilon).force)


@wp.func
def beside(s: Shape, k: int, n: wp.vec3, gap: float, reach: float, slip: wp.vec3, stiffness: float, friction: float, epsilon: float):
    """A point against an obstacle. It may be inside: gap below 0."""
    out = Touching()
    load = stiffness * (reach - gap) * (reach - gap) / reach
    across = slip - wp.dot(slip, n) * n
    l = wp.length(across)
    grip = friction * load / wp.max(l, epsilon)
    if l < epsilon:
        grip = friction * load * (2.0 - l / epsilon) / epsilon
    out.force = grip * across - load * n
    out.resist = grip * wp.identity(3, dtype=wp.float32) + (2.0 * stiffness * (reach - gap) / reach - grip) * wp.outer(n, n)
    return out


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _press(s: Shape, x: wp.array[wp.vec3], start: wp.array[wp.vec3], faces: wp.array2d[wp.int32], edges: wp.array2d[wp.int32],
           vertices: wp.array[wp.int32], face_ids: wp.array[wp.int32], edge_a: wp.array[wp.int32], edge_b: wp.array[wp.int32],
           radius: float, widest: float, stiffness: float, friction: float, table: FrictionTable, epsilon: float, edge_epsilon: float,
           counts: wp.array[int], drift: wp.array[wp.int32], bucket_ends: wp.array[wp.int32], bucket_radius: float, stride: int, forces: Forces):
    """What lines and all that takes part in a contact with one feel of it."""
    tid = wp.tid()
    count = _contact_bucket_limit(drift, bucket_ends, bucket_radius, widest, 0, int(counts[0]))
    for p in range(tid, count, stride):
        v, f = int(vertices[p]), int(face_ids[p])
        if s.at[v] >= 0:
            ids = wp.vec4i(v, faces[f, 0], faces[f, 1], faces[f, 2])
            hit, apart, bary = _vt_cull_and_closest(x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], widest)
            if hit:
                push(s, ids, wp.vec4(1.0, -bary[0], -bary[1], -bary[2]), False, apart, x, start, radius, stiffness,
                     pair_friction(friction, table, ids), epsilon, forces)
    count = _contact_bucket_limit(drift, bucket_ends, bucket_radius, widest, 1, int(counts[1]))
    for p in range(tid, count, stride):
        e, f = int(edge_a[p]), int(edge_b[p])
        if s.at[edges[e, 0]] >= 0 or s.at[edges[f, 0]] >= 0:
            ids = wp.vec4i(edges[e, 0], edges[e, 1], edges[f, 0], edges[f, 1])
            hit, apart, st = _ee_cull_and_closest(x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], widest, edge_epsilon)
            if hit:
                push(s, ids, wp.vec4(1.0 - st[0], st[0], st[1] - 1.0, -st[1]), True, apart, x, start, radius, stiffness,
                     pair_friction(friction, table, ids), epsilon, forces)


class LineEnergy:
    """Add, for each segment, EA / 2 L (l - L)^2, for each point between two of them EI / 2 L |t1 - t0|^2, with t0 and t1 the
    directions of the segments and L the length that belongs to it at rest, and contact at a line's real thickness.

    lines: nedo.solver.lines.Lines, which solves for their points."""

    in_matrix = "lines"  # solver/linear.py

    def __init__(self, base, lines, solver):
        self.base, self.lines, self.solver = base, lines, solver
        self.none = torch.zeros((0, 0, 3), device=lines.points.device)

    def evaluate(self, candidate, *args, **kw):
        """Without contact at a line's thickness, which only the forces have."""
        energy, terms = self.base.evaluate(candidate, *args, **kw)
        lines = self.lines
        d = candidate[lines.ends[:, 1]] - candidate[lines.ends[:, 0]]
        size, inner = lines.length[lines.begins], lines.inner
        line = (lines.stretch[lines.begins] / size * (d.norm(dim=1) - size).square()).sum() / 2
        t = torch.nn.functional.normalize(d, dim=1)
        line = line + (lines.bend[lines.begins[inner]] * (t[inner + 1] - t[inner]).square().sum(1)).sum() / 2
        return energy + line, dict(terms, line=line)

    @torch.no_grad()
    @summed
    def gradient(self, candidate, inertial, start, body=None, **kw):
        gradient = self.base.gradient(candidate, inertial, start, body, **kw)
        config, lines = self.solver.model.config, self.lines
        v = lambda a: from_torch(a, dtype=wp.vec3)
        planes = [self.none] * 3 if body is None else [body.collision_points, body.collision_displacement, body.collision_normals]
        epsilon, table = config.friction_eps * config.dt, self.solver.base_energy.friction_table
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            wp.launch(_pull, len(lines.points), device=str(candidate.device), inputs=[
                lines.shape, v(candidate), v(start), *map(v, planes), config.body_contact_radius, self.solver.model.material.friction, table,
                epsilon, total()])
            pairs = lines.pairs(self.solver, kw.get("cloth_pairs"), kw.get("pair_counts"))
            if pairs is not None:
                wp.launch(_press, pairs[-1], device=str(candidate.device), inputs=[lines.shape, v(candidate), v(start), *pairs, total()])
        return gradient
