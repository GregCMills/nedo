"""What flies fast starts its time step where its flight leads, as a whole.

A time step begins by moving every point to where it is heading, up to the nearest contact: at most OPENING moves
of DAT's radius (2.5 mm in the engine), with a search for contacts after each. What is further away is left to the
network, which does not get there in its few iterations: a block of flesh thrown at 10 m/s had 6 left after 0.3 s.
More moves would do for free flight, but each takes a search, they do not see fixed obstacles, and at a hit they
push the rear of an object into its front.

So in a time step in which an object as a whole has more than LEAST of those moves to go, it first flies: each piece
of the mesh moves by one and the same vector, the way of its centre of mass, which changes nothing within it. How far:
- Boxes around each piece's way, grown by `reach`, tell which others it may meet. Two that head the same way, such as
  a balloon and its water, move together. Any other two stop where their ways' boxes would begin to overlap.
- Rays from its points along the way find obstacles, however thin. It stops at the contact distance from them.
- What is pinned, held or driven stays, and what is near something else already does too. Those begin as ever.
After that come the usual moves, from there. A flight with nothing in reach ends where the time step should end, so
that nothing is left to solve.

Time steps in which nothing is that fast are the same to the bit as without this file.
"""
import torch
import warp as wp

from ..collision.body import BodyShape
from ..warp_utils import from_torch, warp_stream
from .rigid import Bodies, head_for

wp.set_module_options({"enable_backward": False})

OPENING = wp.constant(8)  # moves that a time step begins with at most
LEAST = 4.0  # moves. Up to 3 a free block of flesh, foam, jelly or rubber keeps to the law without this
MOST_PIECES = wp.constant(128)  # with more, none of them flies
ROUNDS = 8  # in which pieces that fly together find each other, each time about twice as many
ALIKE = 4.0  # moves. Two pieces head the same way if theirs differ by no more
_FAR = wp.constant(1.0e30)
_GRAIN = wp.constant(wp.float64(1.0e-13))  # kg m. Momenta are added up in whole numbers of it, in any order


@wp.struct
class Pieces:
    """What lies together, an object or a part that has come off one: the hard bodies first, then the rest."""

    piece: wp.array[wp.int32]  # of each point the lowest one of its piece, -1 for none
    slot: wp.array[wp.int32]  # of that point the number of the piece
    count: wp.array[wp.int32]
    lo: wp.array[wp.vec3]  # the box around its points
    hi: wp.array[wp.vec3]
    total: wp.array2d[wp.int64]  # mass times way of its points, on each axis, and their mass
    way: wp.array[wp.vec3]  # of its centre of mass
    held: wp.array[wp.int32]
    group: wp.array[wp.int32]  # the lowest number among the pieces that it flies with
    group_next: wp.array[wp.int32]
    group_total: wp.array2d[wp.int64]  # the same for a group
    flight: wp.array[wp.vec3]
    share: wp.array[float]  # of its way that a group may fly
    clear: wp.array[wp.int32]  # whether no obstacle is near a group's way


@wp.func
def number(p: Pieces, b: Bodies, i: int):
    """The number of the piece that a point belongs to, -1 for none."""
    if b.owner.shape[0] > 0:
        if b.owner[i] >= 0:
            return b.owner[i]
    if p.piece[i] < 0:
        return -1
    return p.slot[p.piece[i]]


@wp.func
def grains(mass: wp.float64, way: wp.vec3d, k: int):
    """An entry of total."""
    if k == 3:
        return wp.int64(wp.round(mass / _GRAIN))
    return wp.int64(wp.round(mass * way[k] / _GRAIN))


@wp.func
def mean_way(total: wp.array2d[wp.int64], k: int):
    mass = wp.float64(wp.max(total[k, 3], wp.int64(1)))
    return wp.vec3(wp.vec3d(wp.float64(total[k, 0]), wp.float64(total[k, 1]), wp.float64(total[k, 2])) / mass)


@wp.func
def closing(gap_up: float, rate_up: float, gap_down: float, rate_down: float):
    """The share of their ways at which two boxes begin to overlap on one axis, given how far one is above the
    other and how fast that shrinks, both ways round."""
    t = float(0.0)
    if gap_up > 0.0:
        t = _FAR
        if rate_up > 0.0:
            t = gap_up / rate_up
    if gap_down > 0.0:
        t = _FAR
        if rate_down > 0.0:
            t = gap_down / rate_down
    return t


@wp.func
def apart_until(p: Pieces, i: int, j: int, i_way: wp.vec3, j_way: wp.vec3, reach: float):
    """The share of their ways up to which the boxes around the ways of two pieces do not overlap, more than 1 if
    they never do. A smaller share of either way is as safe."""
    latest = float(0.0)
    for k in range(3):
        up_i = wp.max(i_way[k], 0.0)
        down_i = wp.max(-i_way[k], 0.0)
        up_j = wp.max(j_way[k], 0.0)
        down_j = wp.max(-j_way[k], 0.0)
        latest = wp.max(latest, closing(p.lo[j][k] - p.hi[i][k] - reach, up_i + down_j,
                                        p.lo[i][k] - p.hi[j][k] - reach, up_j + down_i))
    return latest


@wp.func
def together(p: Pieces, i: int, j: int, reach: float, alike: float):
    """Whether two pieces come near each other and head the same way."""
    if p.held[i] + p.held[j] > 0 or wp.length(p.way[i] - p.way[j]) > alike:
        return False
    return apart_until(p, i, j, p.way[i], p.way[j], reach) < 1.0


@wp.kernel
def _farthest(positions: wp.array[wp.vec3], target: wp.array[wp.vec3], longest: wp.array[float]):
    i = wp.tid()
    wp.atomic_max(longest, 0, wp.length(target[i] - positions[i]))


@wp.kernel
def _is_far(longest: wp.array[float], reached: float, far: wp.array[wp.int32]):
    far[0] = wp.int32(wp.isfinite(longest[0]) and longest[0] > reached)
    longest[0] = 0.0


@wp.kernel
def _clear(p: Pieces, hard: int):
    k = wp.tid()
    if k == 0:
        p.count[0] = hard
    p.lo[k] = wp.vec3(_FAR)
    p.hi[k] = wp.vec3(-_FAR)
    for a in range(4):
        p.total[k, a] = wp.int64(0)
        p.group_total[k, a] = wp.int64(0)
    p.held[k] = 0
    p.group[k] = k
    p.share[k] = 1.0
    p.clear[k] = 1


@wp.kernel
def _count(p: Pieces, b: Bodies):
    """Which number a piece gets depends on the order of the GPU's threads, but nothing depends on the number."""
    i = wp.tid()
    if p.piece[i] != i:
        return
    if b.owner.shape[0] > 0:
        if b.owner[i] >= 0:
            return
    p.slot[i] = wp.atomic_add(p.count, 0, 1)


@wp.kernel
def _tie(p: Pieces, home: wp.array[wp.int32], leader: wp.array[wp.int32]):
    """A hard body that soft cells hang on flies with them. home: the lowest of their points, or -1."""
    k = wp.tid()
    if home[k] >= 0 and p.count[0] <= MOST_PIECES:
        p.group[k] = leader[k]
        wp.atomic_min(p.group, p.slot[home[k]], leader[k])


@wp.kernel
def _bound(p: Pieces, b: Bodies, pinned: wp.array[wp.bool], mass: wp.array[float], positions: wp.array[wp.vec3],
           target: wp.array[wp.vec3]):
    i = wp.tid()
    k = number(p, b, i)
    if k < 0 or p.count[0] > MOST_PIECES:
        return
    wp.atomic_min(p.lo, k, positions[i])
    wp.atomic_max(p.hi, k, positions[i])
    if b.owner.shape[0] > 0:
        if b.owner[i] >= 0:
            return
    if pinned[i]:
        p.held[k] = 1
    way = wp.vec3d(target[i] - positions[i])
    for a in range(4):
        wp.atomic_add(p.total, k, a, grains(wp.float64(mass[i]), way, a))


@wp.kernel
def _head(p: Pieces, b: Bodies):
    k = wp.tid()
    if k < b.held.shape[0]:
        p.held[k] = b.held[k]
        for a in range(4):
            p.total[k, a] = grains(b.mass[k], b.c_to[k] - b.c[k], a)
    p.way[k] = mean_way(p.total, k)


@wp.kernel
def _join(p: Pieces, reach: float, alike: float, group: wp.array[wp.int32], out: wp.array[wp.int32]):
    i = wp.tid()
    lowest = group[i]
    if p.count[0] <= MOST_PIECES and i < p.count[0]:
        for j in range(p.count[0]):
            if group[j] < lowest and j != i:
                if together(p, i, j, reach, alike):
                    lowest = group[j]
        lowest = wp.min(lowest, group[lowest])
    out[i] = lowest


@wp.kernel
def _gather(p: Pieces, reach: float, alike: float):
    i = wp.tid()
    if p.count[0] > MOST_PIECES or i >= p.count[0]:
        return
    g = p.group[i]
    for a in range(4):
        wp.atomic_add(p.group_total, g, a, p.total[i, a])
    stay = p.held[i] != 0
    for j in range(p.count[0]):
        if not stay and p.group[j] != g:
            stay = together(p, i, j, reach, alike)  # they did not find each other in ROUNDS
    if stay:
        wp.atomic_min(p.share, g, 0.0)


@wp.kernel
def _choose(p: Pieces, least: float):
    """Only what is fast as a whole flies."""
    g = wp.tid()
    way = mean_way(p.group_total, g)
    if p.count[0] > MOST_PIECES or g >= p.count[0] or p.share[g] <= 0.0 or not wp.length(way) > least:
        way = wp.vec3(0.0)
        p.share[g] = 0.0
    p.flight[g] = way


@wp.kernel
def _part(p: Pieces, reach: float, bounds_lo: wp.array2d[float], bounds_hi: wp.array2d[float]):
    """How far each group may fly for the others, and whether an obstacle's box is near its way."""
    i = wp.tid()
    if p.count[0] > MOST_PIECES or i >= p.count[0]:
        return
    g = p.group[i]
    way = p.flight[g]
    share = float(1.0)
    for j in range(p.count[0]):
        if p.group[j] != g:
            share = wp.min(share, apart_until(p, i, j, way, p.flight[p.group[j]], reach))
    wp.atomic_min(p.share, g, share)
    for c in range(bounds_lo.shape[0]):
        near = True
        for k in range(3):
            near = near and p.lo[i][k] + wp.min(way[k], 0.0) - reach < bounds_hi[c, k] and (
                p.hi[i][k] + wp.max(way[k], 0.0) + reach > bounds_lo[c, k])
        if near:
            p.clear[g] = 0


@wp.kernel
def _look_ahead(p: Pieces, b: Bodies, positions: wp.array[wp.vec3], shapes: wp.array[BodyShape], closed: wp.array[wp.int32],
                moved: wp.array[float], margin: float):
    """How far each group may fly for obstacles, which stand where they are at the end of the step. moved: how far
    they went for that. One may have come over a point, which then stays: from inside, the nearest way out may be
    the far side."""
    i, c = wp.tid()
    k = number(p, b, i)
    if k < 0 or p.count[0] > MOST_PIECES:
        return
    g = p.group[k]
    if p.clear[g] != 0 or p.share[g] <= 0.0:
        return
    way = p.flight[g]
    length = wp.length(way)
    if length <= 0.0:
        return
    direction = way / length
    mesh = shapes[c].mesh
    near = wp.mesh_query_point_no_sign(mesh, positions[i], margin + moved[c])
    if near.result:
        if moved[c] > 0.0 or wp.dot(wp.mesh_eval_face_normal(mesh, near.face), direction) < 0.0:
            wp.atomic_min(p.share, g, 0.0)
            return
    start = float(0.0)
    for _ in range(4):
        hit = wp.mesh_query_ray(mesh, positions[i] + start * direction, direction, length + 20.0 * margin - start)
        if not hit.result:
            return
        if hit.sign > 0.0 or closed[c] == 0:
            # Off the surface by `margin`, however flat the way meets it.
            stop = start + hit.t - margin / wp.max(wp.abs(wp.dot(hit.normal, direction)), 0.05)
            wp.atomic_min(p.share, g, wp.max(stop / length, 0.0))
            return
        start += hit.t + 1.0e-5  # out of what it had sunk into


@wp.kernel
def _any(p: Pieces, flies: wp.array[wp.int32]):
    if p.share[wp.tid()] > 0.0:
        flies[0] = 1


@wp.kernel
def _fly(p: Pieces, b: Bodies, positions: wp.array[wp.vec3], inertial: wp.array[wp.vec3], fall: float,
         candidate: wp.array[wp.vec3], target: wp.array[wp.vec3]):
    i = wp.tid()
    candidate[i] = positions[i]
    k = number(p, b, i)
    if k < 0 or p.count[0] > MOST_PIECES:
        return
    g = p.group[k]
    candidate[i] = positions[i] + p.share[g] * p.flight[g]
    if p.share[g] >= 1.0 and p.clear[g] != 0:  # it falls freely, whatever the last step was like
        target[i] = inertial[i] - wp.vec3(0.0, fall, 0.0)


@wp.kernel
def _fly_hard(p: Pieces, b: Bodies):
    """The same for the hard bodies' own places. Their step then is what is left of their way."""
    k = wp.tid()
    move, free = wp.vec3(0.0), False
    if b.held[k] == 0 and p.count[0] <= MOST_PIECES:
        g = p.group[k]
        move = p.share[g] * p.flight[g]
        free = p.share[g] >= 1.0 and p.clear[g] != 0
    b.c_from[k] = b.c[k] + wp.vec3d(move)
    b.q_from[k] = b.q[k]
    if b.held[k] != 0:
        head_for(b, k, b.c_held[k], b.q_held[k])
    elif free:
        head_for(b, k, b.c_free[k], b.q_free[k])
    else:
        head_for(b, k, b.c_to[k], b.q_free[k])


@wp.kernel
def _wait(b: Bodies):
    b.share[wp.tid()] = 0.0


def pieces(model, rounds=None):
    """Of each point the lowest one that it hangs together with, and whether that could not be told in so many
    rounds. Without a number of rounds: until it is."""
    count = len(model.rest)
    links = [model.edges.long()] + ([] if model.tets is None else [model.tets.long()]) + ([] if model.ties is None else [model.ties])
    piece = torch.arange(count, device=model.rest.device)
    done = 0
    while True:
        for corners in links:
            at, lowest = corners.reshape(-1), piece[corners].amin(1, keepdim=True).expand(corners.shape).reshape(-1)
            piece = piece.scatter_reduce(0, piece[at], lowest, "amin").scatter_reduce(0, at, lowest, "amin")
        piece = piece[piece]
        piece = piece[piece]
        apart = torch.stack([(piece[corners] != piece[corners[:, :1]]).any() for corners in links]).any()
        done += 1
        if done == rounds or (rounds is None and not apart):
            return piece, apart


class Flight:
    """The buffers for one solver. Captured graphs hold their addresses."""

    def __init__(self, solver):
        device, count = solver.model.rest.device, len(solver.model.rest)
        self.solver, self.device, self.points = solver, device, count
        ints = lambda n: torch.zeros(n, dtype=torch.int32, device=device)
        vectors = lambda: torch.zeros((MOST_PIECES, 3), device=device)
        self.t = dict(piece=ints(count), slot=ints(count), count=ints(1), held=ints(MOST_PIECES), group=ints(MOST_PIECES),
                      group_next=ints(MOST_PIECES), clear=ints(MOST_PIECES), share=torch.zeros(MOST_PIECES, device=device),
                      total=torch.zeros((MOST_PIECES, 4), dtype=torch.int64, device=device),
                      group_total=torch.zeros((MOST_PIECES, 4), dtype=torch.int64, device=device),
                      **{k: vectors() for k in ("lo", "hi", "way", "flight")})
        self.struct = Pieces()
        ties = 0 if solver.bodies is None else solver.bodies.count
        own = dict(self.t)
        self.t.update(home=ints(ties), leader=ints(ties))
        for name, array in own.items():
            setattr(self.struct, name, from_torch(array, dtype=wp.vec3 if array.ndim == 2 and array.is_floating_point() else None))
        self.longest, self.far, self.flies = torch.zeros(1, device=device), ints(1), ints(1)
        self.longest_wp, self.far_wp, self.flies_wp = map(from_torch, (self.longest, self.far, self.flies))
        self.nobody = Bodies()
        self.no_bounds = from_torch(torch.zeros((0, 3), device=device))
        self.pinned, self.mass = solver.model.pinned.contiguous(), torch.zeros(count, device=device)
        self.shapes = None
        self.fit(*pieces(solver.model))

    def fit(self, piece, apart):
        """Take the pieces of another mesh."""
        model = self.solver.model
        alone = torch.zeros_like(piece).index_add_(0, piece, torch.ones_like(piece))[piece] == 1
        drops = alone & (model.vertex_mass.reshape(-1) > 0)  # a liquid's points are one piece
        piece = torch.where(drops, drops.int().argmax(), piece)
        piece = torch.where(alone & ~drops, -1, piece)  # spare room
        self.t["piece"].copy_(torch.where(apart, -1, piece))
        self.mass.copy_(model.vertex_mass.reshape(-1))
        self.tie()

    def tie(self):
        """Tell the soft points of an object from those of its hard bodies (hung.py), which are pieces of their own that
        fly with them."""
        bodies = self.solver.bodies
        if bodies is None or bodies.hung is None:
            return
        piece, owner = self.t["piece"].long(), bodies.t["owner"].long()
        soft = (owner < 0) & (piece >= 0)
        points = torch.arange(len(piece), device=self.device)
        lowest = torch.full_like(piece, len(piece)).scatter_reduce(0, piece[soft], points[soft], "amin")
        hard = owner >= 0
        body = torch.full((bodies.count,), len(piece), device=self.device).scatter_reduce(0, owner[hard], piece[hard], "amin")
        home, last = lowest[body], bodies.count
        first = torch.full_like(piece, last).scatter_reduce(0, body, torch.arange(last, device=self.device), "amin")
        self.t["home"].copy_(torch.where(home < len(piece), home, -1))
        self.t["leader"].copy_(first[body])
        self.t["piece"].copy_(torch.where(soft, lowest[piece.clamp_min(0)], piece))

    def launch(self, kernel, count, inputs):
        with wp.ScopedStream(warp_stream(self.device), sync_enter=False, sync_exit=False):
            wp.launch(kernel, count, inputs=inputs, device=str(self.device))

    def look(self, positions, target):
        """Set `far`: whether any point is fast enough to look into it."""
        vec = lambda a: from_torch(a, dtype=wp.vec3)
        self.launch(_farthest, self.points, [vec(positions), vec(target), self.longest_wp])
        self.launch(_is_far, 1, [self.longest_wp, LEAST * self.solver.dat.radius, self.far_wp])

    def obstacles(self):
        """The fixed obstacles' meshes, which the solver has fitted to where they are at the end of the step."""
        query = self.solver.body_query
        if query is None:
            return None
        meshes = query.component_meshes if len(query.components) > 1 else [query.mesh]
        if self.shapes is None or self.shapes[0] != [m.id for m in meshes]:
            shapes = []
            for mesh in meshes:
                shape = BodyShape()
                shape.mesh = mesh.id
                shapes.append(shape)
            self.shapes = [m.id for m in meshes], wp.array(shapes, dtype=BodyShape, device=str(self.device))
        return self.shapes[1]

    def plan(self, positions, target):
        """How far which piece flies. Sets `flies`: whether any does."""
        solver, p, vec = self.solver, self.struct, lambda a: from_torch(a, dtype=wp.vec3)
        bodies, query, radius = solver.bodies, solver.body_query, solver.dat.radius
        b, hard = (self.nobody, 0) if bodies is None else (bodies.struct, bodies.count)
        reach, alike = float(solver.config.query_radius), ALIKE * radius
        self.launch(_clear, MOST_PIECES, [p, hard])
        self.launch(_count, self.points, [p, b])
        if bodies is not None and bodies.hung is not None:
            self.launch(_tie, hard, [p, from_torch(self.t["home"]), from_torch(self.t["leader"])])
        self.launch(_bound, self.points, [p, b, self.pinned, from_torch(self.mass), vec(positions), vec(target)])
        self.launch(_head, MOST_PIECES, [p, b])
        for k in range(ROUNDS):
            self.launch(_join, MOST_PIECES, [p, reach, alike, *(p.group, p.group_next)[::1 - 2 * (k % 2)]])
        self.launch(_gather, MOST_PIECES, [p, reach, alike])
        self.launch(_choose, MOST_PIECES, [p, LEAST * radius])
        shapes = self.obstacles()
        bounds = (self.no_bounds, self.no_bounds) if shapes is None else (query._bounds_lo_wp, query._bounds_hi_wp)
        self.launch(_part, MOST_PIECES, [p, reach, *bounds])
        if shapes is not None:
            self.launch(_look_ahead, (self.points, len(query.components)), [
                p, b, vec(positions), shapes, query._comp_closed_wp, query._comp_disp_wp,
                float(solver.model.config.body_contact_radius)])
        self.flies.zero_()
        self.launch(_any, MOST_PIECES, [p, self.flies_wp])

    def fly(self, positions, inertial, target, candidate):
        """Write into candidate where each point is once the objects have flown, and into target where it should
        be at the end. The caller then looks for contacts and obstacles there."""
        solver, p, vec = self.solver, self.struct, lambda a: from_torch(a, dtype=wp.vec3)
        bodies, config = solver.bodies, solver.model.config
        b = self.nobody if bodies is None else bodies.struct
        self.launch(_fly, self.points, [p, b, vec(positions), vec(inertial), float(config.gravity * config.dt**2),
                                        vec(candidate), vec(target)])
        if bodies is not None:
            self.launch(_fly_hard, bodies.count, [p, b])
            bodies.place(target)
            self.launch(_wait, bodies.count, [b])  # they stand at the start of that step until the limiter lets them go
            bodies.place(candidate)
