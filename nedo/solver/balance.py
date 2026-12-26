"""Whole objects beside the network, so that a push is worth the same on both sides.

The network works on every point and leaves a little of the net force on each object undone. Mostly that does no
harm. It does in two cases:
- A soft object touches a hard body that moves by itself (rigid.py). The body makes an exact step for its own side,
  the soft one does not for its own: the hit makes or swallows momentum.
- A solid is stiff for its weight, like foam. A push then goes through many cells in one time step, and the
  network, which passes news from neighbour to neighbour, loses track of the object as a whole.
  It then slides on a floor as if there were next to no friction. Loose cloth loses friction too, but asks for nothing
  here: it would need its steps to stop at contacts, and friction with the push that is left after the step. Where others
  ask, it takes part, but goes no further than GENTLY allows: as a stiff whole it was thrown off what it had fallen on.

In a time step in which that is so and the objects are near each other, every EACH-th iteration also solves for how
all free objects move as a whole: one Newton step together, six numbers each, soft ones without pins and rigid
bodies alike. It allows for what the network moves in the same iteration. The points of soft objects go only a part
of their step, the same for all, so that no point goes further than SHARE of the way that the objects cover against
each other in the time step: the network has to make up for it inside the objects. It keeps its memory as its own move
left it. LAST iterations without the network end the time step, for what is then left between whole objects. There
the step is shortened by the smallest share that the limiter gives to any point: were only the points at the
contact held back, the rest of a soft object would be pushed onto them. With SolverConfig.finish_held_objects off, a step
in which only held or led things ask goes without them.

What the limiter holds back of the last of these steps is missing in the places, but still counts for the speeds: what comes
fast waits in front of a sheet until that gives way, and keeps its momentum meanwhile (_keep_speed).

Every other time step, and a scene that can have no such contact, is the same to the bit as without this file. Only
the recorded graph (graph.py) has whole objects, which is what the engine runs on a GPU.
"""
import numpy as np
import torch
import warp as wp
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..warp_utils import from_torch, warp_stream
from . import joined
from .flight import pieces
from .rigid import (LANES, MANY, MOST, Bodies, Inert, _collect, _collect_many, _newton, add_inert, centre_now, left_inverse, resistance, turn_now, turned, units,
                    warps, way, whole)

wp.set_module_options({"enable_backward": False})


EACH = 2  # of so many iterations with the network one has whole objects beside it
FASTEST = 100.0  # m/s: sums have room for what changes a soft object's speed by this in one time step
LAST = 2  # iterations without the network at the end of a time step
GENTLY = 40.0  # m/s^2: what those give a sheet at most, 4 times its weight
SHARE = 0.03  # of the way that objects cover against each other in a time step
STIFF = 5.0  # above this a solid is stiff for its weight: the cells that a push gets through in one time step, squared
COARSE = 8, 12  # powers of 2: an object whose turn weighs fewer units than the first gets finer ones, so that it weighs the second
ROUNDS = 5  # in which points pass on which piece they belong to, each about four times as far as the last
THREADS = 84 * 4 * 64  # for a loop over the contact pairs, or as many as there are points

# What a point belongs to: nothing that is free to move, a soft object, one that is stiff for its time step, a hard one.
_SOFT, _STIFF_ONE, _HARD = wp.constant(1), wp.constant(2), wp.constant(3)


@wp.func
def counts(a: int, b: int):
    """Whether contact between two such points asks for whole objects. Two hard ones have rigid.py."""
    return a == _STIFF_ONE or b == _STIFF_ONE or (a > 0 and b > 0 and (a == _HARD or b == _HARD))


@wp.kernel
def _who_is_led(b: Bodies, group: wp.array[wp.int32], rigid: int, led: wp.array[int]):
    """Of each row whether it goes nowhere by itself: a body that is led in this time step, or a soft object with rigid
    parts that are all led."""
    k = wp.tid()
    parts, free = int(0), int(0)
    if k < rigid:
        parts, free = 1, wp.int32(b.held[k] == 0)
    elif group.shape[0] > 0:
        for i in range(rigid):
            if group[i] == k:
                parts += 1
                free += wp.int32(b.held[i] == 0)
    led[k] = wp.int32(parts > 0 and free == 0)


@wp.func
def kind_now(owner: wp.array[wp.int32], kind: wp.array[wp.int32], led: wp.array[int], i: int):
    """What a point belongs to. What is led counts like any soft object, so a loose hard body on it still asks."""
    if kind[i] > _SOFT and led.shape[0] > 0 and led[wp.max(owner[i], 0)] != 0:
        return _SOFT
    return kind[i]


@wp.func
def speed_apart(owner: wp.array[wp.int32], kind: wp.array[wp.int32], led: wp.array[int], v: wp.array[wp.vec3], i: int, j: int):
    """How fast two points move against each other, -1 if they do not count."""
    if owner[i] != owner[j] and counts(kind_now(owner, kind, led, i), kind_now(owner, kind, led, j)):
        return wp.length(v[i] - v[j])
    return -1.0


@wp.kernel
def _near(owner: wp.array[wp.int32], kind: wp.array[wp.int32], x: wp.array[wp.vec3], v: wp.array[wp.vec3],
          points: wp.array2d[wp.vec3], shift: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3], radius: float, dt: float,
          faces: wp.array2d[wp.int32], edges: wp.array2d[wp.int32],
          vertices: wp.array[wp.int32], face_ids: wp.array[wp.int32], edge_a: wp.array[wp.int32],
          edge_b: wp.array[wp.int32], pair_counts: wp.array[int], stride: int, led: wp.array[int], seen: wp.array[float]):
    """The highest speed at which objects move against each other, or against an obstacle, where they are near and it
    counts. The contact pairs say where that is. led: empty, or which objects do not ask."""
    tid = wp.tid()
    fastest = float(-1.0)
    if tid < kind.shape[0]:
        if kind[tid] != _HARD and counts(kind_now(owner, kind, led, tid), 0):
            for shape in range(points.shape[1]):
                way = v[tid] * dt - shift[tid, shape]
                gap = wp.dot(x[tid] - points[tid, shape], normals[tid, shape])
                if gap + wp.min(wp.dot(way, normals[tid, shape]), 0.0) < 2.0 * radius:
                    fastest = wp.max(fastest, wp.length(way) / dt)
    for pair in range(tid, int(pair_counts[0]), stride):
        fastest = wp.max(fastest, speed_apart(owner, kind, led, v, vertices[pair], faces[face_ids[pair], 0]))
    for pair in range(tid, int(pair_counts[1]), stride):
        fastest = wp.max(fastest, speed_apart(owner, kind, led, v, edges[edge_a[pair], 0], edges[edge_b[pair], 0]))
    if fastest >= 0.0:
        wp.atomic_max(seen, 0, fastest)


@wp.kernel
def _start(b: Bodies, lead: wp.array[wp.int32], x: wp.array[wp.vec3], seen: wp.array[float], called: wp.array[float], dt: float,
           near: wp.array[int], running: wp.array[int], beside: wp.array[int], flags: wp.array[int]):
    """What a soft object's turn is about: any point near its middle will do, the matrix knows where the mass is. And
    which iterations come now, those with whole objects beside the network or those without."""
    i = wp.tid()
    if lead[i] >= 0:
        b.c_at[i] = wp.vec3d(x[lead[i]])
    if i == 0:
        if called.shape[0] > 0:
            seen[0] = wp.max(seen[0], called[0])
        near[0] = wp.int32(seen[0] >= 0.0)
        b.most[0] = wp.max(9.81 * dt * dt, SHARE * seen[0] * dt)
        beside[0] = near[0]
        running[0] = 1 - near[0]
        if flags.shape[0] > 0 and near[0] == 0:
            flags[0] = 1  # not foreseen (course.py)
        seen[0] = -1.0


@wp.kernel(grid_stride=False)
def _weigh(b: Bodies, near: wp.array[int], x: wp.array[wp.vec3]):
    """How the inertia of each soft object resists a move and a turn. Once in a time step will do: it only finds the
    way to go."""
    if near[0] == 0:
        return
    i, k, out = wp.tid(), int(-1), Inert()
    if i < x.shape[0] and b.point[wp.min(i, x.shape[0] - 1)] > 0.0:
        k = b.owner[i]
        part = resistance(wp.vec3(wp.vec3d(x[i]) - b.c_at[k]), wp.vec3(0.0, 1.0, 0.0), b.point[i], b.point[i])
        for j in range(21):
            out[j] = whole(part[6 + j], b.unit[k][1])
    add_inert(k, out, b.inert)


@wp.kernel
def _gently(b: Bodies, limit: wp.array[float], reach: wp.array[float]):
    """A sheet bends rather than going along as a whole. It goes no further than its limit."""
    k = wp.tid()
    if limit[k] <= 0.0:
        return
    way = float(wp.length(wp.vec3d(b.step[k, 0], b.step[k, 1], b.step[k, 2]))
                + wp.length(wp.vec3d(b.step[k, 3], b.step[k, 4], b.step[k, 5])) * wp.float64(reach[k]))
    if way > limit[k]:
        for c in range(6):
            b.step[k, c] = b.step[k, c] * wp.float64(limit[k] / way)


@wp.kernel
def _carry(b: Bodies, rigid: int, x: wp.array[wp.vec3], move: wp.array[wp.vec3], share: wp.array[float]):
    """How the whole step moves each point."""
    i = wp.tid()
    if i == 0:
        share[0] = 1.0
    k = b.owner[i]
    if k < 0:
        move[i] = wp.vec3(0.0)
    elif k < rigid:
        move[i] = wp.vec3(b.c_to[k] + b.r_to[k] * b.local[i] - wp.vec3d(x[i]))
    else:
        turn = wp.vec3d(b.step[k, 3], b.step[k, 4], b.step[k, 5])
        move[i] = wp.vec3(wp.vec3d(b.step[k, 0], b.step[k, 1], b.step[k, 2]) + wp.cross(turn, wp.vec3d(x[i]) - b.c_at[k]))


@wp.kernel
def _least(owner: wp.array[wp.int32], reference: wp.array[wp.vec3], current: wp.array[wp.vec3],
           move: wp.array[wp.vec3], fractions: wp.array[float], radius: float, share: wp.array[float]):
    """The smallest share that any point may go: past no other surface, and not beyond the distance for which the
    contact pairs are known."""
    i = wp.tid()
    if owner[i] < 0:
        return
    s = float(fractions[i])
    d = move[i]
    offset = current[i] - reference[i]
    a = wp.dot(d, d)
    if a > 0.0 and wp.length(offset + s * d) > radius:
        h, c = wp.dot(offset, d), wp.dot(offset, offset) - radius * radius
        disc = wp.sqrt(wp.max(h * h - a * c, 0.0))
        root = float(0.0)
        if h >= 0.0:
            root = -c / wp.max(h + disc, 1.0e-30)
        else:
            root = (disc - h) / a
        s = wp.min(s, wp.clamp(root, 0.0, 1.0))
    if s < 1.0:
        wp.atomic_min(share, 0, s)


@wp.kernel
def _go(b: Bodies, rigid: int, move: wp.array[wp.vec3], share: wp.array[float], x: wp.array[wp.vec3]):
    i = wp.tid()
    k = b.owner[i]
    if k < 0:
        return
    if k >= rigid:
        x[i] = x[i] + share[0] * move[i]
        return
    b.share[k] = share[0]
    x[i] = wp.vec3(centre_now(b, k) + wp.quat_rotate(turn_now(b, k), b.local[i]))


@wp.kernel
def _centres_after(b: Bodies, rigid: int):
    i = wp.tid()
    if i < rigid:
        b.c_at[i] = centre_now(b, i)


@wp.func
def ends(status: wp.array[int], finish: wp.array[int]):
    """Whether this replay ends the time step, as in graph.py."""
    return finish[0] != 0 and status[0] == status[2] and status[1] == 0


@wp.func
def spin_of(b: Bodies, k: int, q: wp.quatd, dt: wp.float64):
    """The angular momentum that a body gains on its way from where it would turn freely to q (rigid.py, _finish)."""
    t, r = way(q, b.q_free[k]), wp.quat_to_matrix(b.q_free[k])
    return wp.transpose(left_inverse(t)) * (r * (b.inertia[k] * (wp.transpose(r) * t))) / dt


@wp.kernel
def _is_held(due: wp.array[int], share: wp.array[float], status: wp.array[int], finish: wp.array[int], held: wp.array[int]):
    held[0] = wp.int32(due[0] != 0 and share[0] < 1.0 and ends(status, finish))


@wp.func
def link(links: wp.array2d[int], came: wp.array[float], one: int, other: int, v_one: wp.vec3, v_other: wp.vec3):
    if one >= 0 and other >= 0 and one != other:
        wp.atomic_or(links, one, other // 32, wp.int32(1) << (other % 32))
        wp.atomic_or(links, other, one // 32, wp.int32(1) << (one % 32))
    elif one >= 0 and other < 0:
        wp.atomic_max(came, one, wp.length(v_other))
    elif other >= 0 and one < 0:
        wp.atomic_max(came, other, wp.length(v_one))


@wp.kernel
def _links(objects: wp.array[wp.int32], x: wp.array[wp.vec3], before: wp.array[wp.vec3],
           points: wp.array2d[wp.vec3], shift: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3], radius: float, dt: float,
           faces: wp.array2d[wp.int32], edges: wp.array2d[wp.int32], vertices: wp.array[wp.int32], face_ids: wp.array[wp.int32],
           edge_a: wp.array[wp.int32], edge_b: wp.array[wp.int32], pair_counts: wp.array[int], stride: int,
           links: wp.array2d[int], came: wp.array[float]):
    """Which objects are in contact, as far as the contact pairs tell, and how fast each of them, or an obstacle that it
    touches, was at the start of the time step."""
    tid = wp.tid()
    if tid < objects.shape[0] and objects[tid] >= 0:
        fastest = wp.length(before[tid])
        for shape in range(points.shape[1]):
            if wp.dot(x[tid] - points[tid, shape], normals[tid, shape]) < 2.0 * radius:
                fastest = wp.max(fastest, wp.length(shift[tid, shape]) / dt)
        wp.atomic_max(came, objects[tid], fastest)
    for pair in range(tid, int(pair_counts[0]), stride):
        a, b = vertices[pair], faces[face_ids[pair], 0]
        link(links, came, objects[a], objects[b], before[a], before[b])
    for pair in range(tid, int(pair_counts[1]), stride):
        c, d = edges[edge_a[pair], 0], edges[edge_b[pair], 0]
        link(links, came, objects[c], objects[d], before[c], before[d])


@wp.kernel
def _groups(links: wp.array2d[int], line: wp.array[int], together: wp.array[int], came: wp.array[float], kept: wp.array[float]):
    """What is linked, also through others, is one group, called by its first object. One thread does it all."""
    count = together.shape[0]
    for i in range(count):
        together[i] = -1
        kept[i] = 1.0
    for i in range(count):
        if together[i] >= 0:
            continue
        together[i] = i
        line[0] = i
        done, known = int(0), int(1)
        while done < known:
            a = line[done]
            done += 1
            came[i] = wp.max(came[i], came[a])
            for w in range(links.shape[1]):
                bits = links[a, w]
                if bits == 0:
                    continue
                for s in range(32):
                    o = 32 * w + s
                    if (bits >> s) & 1 != 0 and together[o] < 0:
                        together[o] = i
                        line[known] = o
                        known += 1


@wp.kernel
def _may_keep(objects: wp.array[wp.int32], together: wp.array[int], came: wp.array[float], move: wp.array[wp.vec3],
              share: wp.array[float], velocity: wp.array[wp.vec3], dt: float, kept: wp.array[float]):
    """How much of the speed that is held back may stay, for each group of things in contact: what makes no point faster
    than it is, or than the fastest thing that came into the group, but for one step of gravity. A crumb between two
    others can be asked to go centimetres in one step. That is no speed that waits, and a part of it that just fits would
    still be a kick, in every step anew. So what asks for more energy than came counts by as much less."""
    i = wp.tid()
    if objects[i] < 0:
        return
    k = together[objects[i]]
    v, more = velocity[i], (1.0 - share[0]) / dt * move[i]
    most = wp.max(came[k], wp.length(v)) + 9.81 * dt
    if wp.length(v + more) <= most:
        return
    a, h, room = wp.dot(more, more), wp.dot(v, more), wp.max(most * most - wp.dot(v, v), 0.0)
    root = wp.sqrt(h * h + a * room)
    part = (root - h) / a
    if h > 0.0:
        part = room / (root + h)
    part = wp.min(part, most * most / wp.length_sq(v + more))
    if not (part >= 0.0):
        part = 0.0  # a step that is no number
    wp.atomic_min(kept, k, wp.min(part, 1.0))


@wp.kernel
def _keep_speed(b: Bodies, rigid: int, objects: wp.array[wp.int32], rows: wp.array[wp.int32], together: wp.array[int],
                move: wp.array[wp.vec3], share: wp.array[float], velocity: wp.array[wp.vec3], dt: float, kept: wp.array[float]):
    """What the limiter held back of the last step is missing in the place, but not in the speed. The same part of it for
    all that touch, so that none gains from another what that one does not lose. Where the bound cuts, the rest of what was
    held back is lost."""
    i = wp.tid()
    if i < velocity.shape[0] and objects[i] >= 0:
        left = kept[together[objects[i]]] * (1.0 - share[0])
        if left > 0.0:
            velocity[i] = velocity[i] + left / dt * move[i]
    if i < rigid:
        rest = kept[together[rows[i]]] * (1.0 - share[0])
        if rest > 0.0:
            step = wp.float64(dt)
            b.v[i] = b.v[i] + wp.float64(rest) / step * wp.vec3d(b.step[i, 0], b.step[i, 1], b.step[i, 2])
            goal = turned(wp.float64(share[0] + rest) * wp.vec3d(b.step[i, 3], b.step[i, 4], b.step[i, 5]), b.q_from[i])
            b.spin[i] = b.spin[i] + spin_of(b, i, goal, step) - spin_of(b, i, turn_now(b, i), step)


@wp.func
def whole_way(b: Bodies, i: int, x: wp.vec3):
    """How the step of its object moves a point."""
    k = wp.max(b.owner[i], 0)
    turn = wp.vec3d(b.step[k, 3], b.step[k, 4], b.step[k, 5])
    return wp.vec3(wp.vec3d(b.step[k, 0], b.step[k, 1], b.step[k, 2]) + wp.cross(turn, wp.vec3d(x) - b.c_at[k]))


@wp.kernel
def _add(b: Bodies, rigid: int, x: wp.array[wp.vec3], move: wp.array[wp.vec3], asked: wp.array[wp.vec3],
         proposal: wp.array[wp.vec3], relative: int):
    """Move the soft objects' points by the part of the step that they go."""
    i = wp.tid()
    k = b.owner[i]
    move[i] = wp.vec3(0.0)
    if k >= rigid:
        move[i] = b.part[0] * whole_way(b, i, x[i])
        asked[i] = b.own[i] + move[i]
        # In this order in both cases: spare room and pins elsewhere change no digit (room.py).
        if relative != 0:
            proposal[i] = asked[i]
        elif wp.length_sq(move[i]) > 0.0:
            proposal[i] = x[i] + asked[i]


class Balance:
    """For one solver. owner: the object of each vertex, -1 for those of none and of objects with pins. The bodies
    of rigid.py come first, and share their places with this."""

    @staticmethod
    def of(solver):
        """None if no object of the scene can need it. A mesh that is cut may come apart."""
        rigid = 0 if solver.bodies is None else solver.bodies.count
        stiff = free_objects(solver.model, solver.bodies)[3]
        count = min(MOST, rigid + len(stiff))  # of too many the smallest go without
        if not len(stiff) or count == rigid or not (rigid or solver.called is not None or stiff.max() > STIFF * (1.0 if solver.room is None else 0.5)):
            return None
        if solver.room is not None:
            count = max(count, min(MOST, rigid + 2 * len(stiff) + 16))
        return Balance(solver, count, rigid)

    @staticmethod
    def lacks(balance, solver):
        """Whether the graph that has this balance, or None, was recorded without something that the solver's mesh now
        needs: the engine then makes a new solver, as for a mesh that has too many points."""
        rigid = 0 if solver.bodies is None else solver.bodies.count
        solver.free = free_objects(solver.model, solver.bodies)
        stiff = solver.free[3]
        ready = balance is not None
        return bool((stiff.max(initial=0.0) > STIFF and not ready)
                    or (balance is not None and min(MOST, rigid + len(stiff)) > balance.count))

    def __init__(self, solver, count, rigid):
        model = solver.model
        device, points = model.rest.device, len(model.rest)
        self.count, self.points, self.rigid, self.device = count, points, rigid, device
        self.kind = torch.zeros(points, dtype=torch.int32, device=device)
        double = lambda *shape: torch.zeros(shape, dtype=torch.float64, device=device)
        ahead = double(count, 4)
        ahead[:, 3] = 1.0
        t = dict(owner=torch.full((points,), -1, dtype=torch.int32, device=device), point=torch.zeros(points, device=device),
                 index=torch.arange(points, dtype=torch.int32, device=device),
                 lead=torch.zeros(points, dtype=torch.int32, device=device), local=double(points, 3),
                 stiffness=torch.zeros(count, device=device), unit=torch.ones((count, 2), device=device),
                 full=torch.zeros(count, dtype=torch.int32, device=device), held=torch.zeros(count, dtype=torch.int32, device=device),
                 share=torch.ones(count, device=device), sums=torch.zeros((count * count, 27), dtype=torch.int64, device=device),
                 touch=torch.zeros(count * count, dtype=torch.int32, device=device), factor=torch.zeros((count, 21), device=device),
                 right=double(count, 6), step=double(count, 6), mass=double(count), inertia=double(count, 3, 3), r_to=double(count, 3, 3),
                 **{k: double(count, 3) for k in ("c", "c_free", "c_from", "c_at", "c_to", "c_best", "c_held", "spin_held", "v", "spin", "before")},
                 **{k: ahead.clone() for k in ("q", "q_free", "q_from", "q_best", "q_held")})
        kinds = dict(dict.fromkeys(("local", "v", "spin", "before", "c", "c_free", "c_from", "c_at", "c_to", "c_best", "c_held", "spin_held"), wp.vec3d),
                     **dict.fromkeys(("q", "q_free", "q_from", "q_best", "q_held"), wp.quatd), inertia=wp.mat33d, r_to=wp.mat33d, unit=wp.vec2)
        bodies = solver.bodies
        if bodies is not None:  # from now on theirs are the first rows of these
            for k in ("stiffness", "unit", "full", "held", "share", "factor", "step", "mass", "inertia", "r_to", "c", "c_free", "c_from", "c_at", "c_to", "c_best",
                      "c_held", "spin_held", "v", "spin", "before", "q", "q_free", "q_from", "q_best", "q_held"):
                t[k][:rigid].copy_(bodies.t[k])
                bodies.t[k] = t[k][:rigid]
                setattr(bodies.struct, k, from_torch(bodies.t[k], dtype=kinds.get(k)))
        self.t, self.struct, self.struct_beside = t, Bodies(), Bodies()
        for struct in (self.struct, self.struct_beside):
            for k, a in t.items():
                setattr(struct, k, from_torch(a, dtype=kinds.get(k)))
            struct.cluster, struct.due = from_torch(torch.zeros(0, dtype=torch.int32, device=device)), from_torch(double(0, 6))
            if bodies is not None:
                struct.rails, struct.tie = bodies.struct.rails, bodies.struct.tie
                struct.cluster, struct.due = bodies.struct.cluster, bodies.struct.due
            struct.own = from_torch(torch.zeros((0, 3), device=device), dtype=wp.vec3)
            struct.alone = from_torch(double(0, 6))
            struct.reach = struct.most = struct.part = from_torch(torch.zeros(0, device=device))
            struct.group = struct.carries = from_torch(torch.zeros(0, dtype=torch.int32, device=device))
            struct.worst = struct.reach
        self.objects, self.group = t["owner"], None  # of each point the object that it moves with
        if bodies is not None and bodies.hung is not None:
            self.objects = t["owner"].clone()
            self.group = torch.arange(count, dtype=torch.int32, device=device)  # of each row the one that counts
            self.struct.group = from_torch(self.group)
            self.beside_owner = t["owner"].clone()  # with the network such objects are left to it and their bodies' own steps
            self.struct_beside.owner = from_torch(self.beside_owner)
            self.carries = torch.zeros(count, dtype=torch.int32, device=device)
            self.struct_beside.carries, self.struct_beside.worst = from_torch(self.carries), bodies.hung.worst_wp
        self.alone, self.reach, self.most, self.part = double(rigid, 6), torch.zeros(count, device=device), torch.zeros(1, device=device), torch.zeros(1, device=device)
        self.limit = torch.zeros(count, device=device)  # how far a sheet goes as a whole in one iteration, m. 0: not a sheet
        self.inert = torch.zeros((count, 21), dtype=torch.int64, device=device)
        self.net = torch.zeros((count * LANES, 8), dtype=torch.int64, device=device)
        self.struct.inert, self.struct.net = from_torch(self.inert), from_torch(self.net)
        self.seen = torch.full((1,), -1.0, device=device)
        self.called = torch.zeros(0, device=device) if solver.called is None else solver.called
        ints = lambda *n: torch.zeros(n, dtype=torch.int32, device=device)
        # Of each row whether it is led, and as `seen` how fast the others come. Empty: whoever asks also gets the end of the step.
        apart = rigid and not solver.config.finish_held_objects
        self.led, self.nobody, self.loose = ints(count if apart else 0), ints(0), torch.full((1 if apart else 0,), -1.0, device=device)
        # For _keep_speed: whether it is asked for, which objects touch, in which group each is, and for each group how
        # fast its things came and how much of the speed they may keep.
        self.held, self.links, self.together, self.line = ints(1), ints(count, (count + 31) // 32), ints(count), ints(count)
        self.came, self.kept, self.itself = torch.zeros(count, device=device), torch.ones(count, device=device), torch.arange(count, dtype=torch.int32, device=device)
        beside = self.struct_beside
        beside.inert, beside.net = self.struct.inert, self.struct.net
        beside.alone, beside.reach, beside.most, beside.part = map(from_torch, (self.alone, self.reach, self.most, self.part))
        self.lead = torch.full((count,), -1, dtype=torch.int32, device=device)  # of each soft object the point nearest its middle
        # Two kernels with the same bits: one is faster where many pairs touch, as they can in a large scene.
        self.many = points >= MANY and torch.device(device).type == "cuda"
        self.move, self.share = torch.zeros((points, 3), device=device), torch.ones(1, device=device)
        self.asked = torch.zeros((points, 3), device=device)  # where the network and this want the points of soft objects
        self.no_orders = torch.zeros(4, dtype=torch.int32, device=device)
        self.no_vectors, self.no_planes = torch.zeros((0, 3), device=device), torch.zeros((0, 0, 3), device=device)

        self.fit(solver)

    def fit(self, solver):
        """For another mesh of the same sizes. The captured graph follows. Of too many pieces the smallest go without."""
        model = solver.model
        owner, lead, reach, stiff = solver.free or free_objects(model, solver.bodies)
        solver.free = None
        n = min(len(lead), self.count - self.rigid)
        owner = torch.as_tensor(np.where((owner >= 0) & (owner < n), owner + self.rigid, -1), dtype=torch.int32, device=self.device)
        above = torch.as_tensor(stiff > STIFF, device=self.device)
        self.kind.copy_(torch.where(owner < 0, 0, torch.where(above[(owner - self.rigid).clamp_min(0).long()], 2, 1)))
        self.t["point"].copy_(torch.where(owner >= 0, model.vertex_mass.reshape(-1).double() / model.config.dt**2, 0.0))
        self.lead.fill_(-1)
        self.lead[self.rigid:self.rigid + n] = torch.as_tensor(lead[:n], dtype=torch.int32, device=self.device)
        self.limit.zero_()
        self.limit[self.rigid:self.rigid + n] = torch.as_tensor(np.where(stiff[:n] > 0, 0.0, GENTLY * model.config.dt**2), dtype=torch.float32, device=self.device)
        self.reach.zero_()
        self.reach[self.rigid:self.rigid + n] = torch.as_tensor(reach[:n], dtype=torch.float32, device=self.device)
        if self.group is not None:
            owner = self._united(owner, solver)
            self.t["point"].masked_fill_(owner < 0, 0.0)
        weight = torch.zeros(self.count, dtype=torch.float64, device=self.device).index_add_(
            0, owner.clamp_min(0).long(), self.t["point"].double() * (owner >= 0)).clamp_min(1.0e-30)
        own = finer(units(FASTEST * weight * model.config.dt, 4 * weight, self.reach), weight, self.reach)
        self.t["unit"][self.rigid:].copy_(own[self.rigid:])
        if solver.bodies is not None:
            theirs = solver.bodies.t["owner"]
            owner = torch.where(theirs >= 0, theirs, owner)
            self.kind.masked_fill_(theirs >= 0, 3)
            self.t["local"].zero_()
            self.t["local"][solver.bodies.t["index"].long()] = solver.bodies.t["local"]
        self.t["owner"].copy_(owner)
        if self.group is not None:
            self._join(owner, own, weight, solver)
        self.current = True

    def _united(self, owner, solver):
        """Soft objects that hang on the same body move as one: all have the number of the first."""
        bodies = solver.bodies
        on = torch.where(bodies.t["owner"] >= 0, bodies.t["owner"], owner)
        corners = on[solver.model.tets[bodies.hung.cells.long()].long()].cpu().numpy()
        soft = np.repeat(corners.max(1), 4)
        some = (corners.ravel() >= 0) & (corners.ravel() < self.rigid) & (soft >= self.rigid)
        pairs = np.unique(np.stack((corners.ravel()[some], soft[some]), 1), axis=0)
        _, ids = connected_components(coo_matrix((np.ones(len(pairs)), tuple(pairs.T)), (self.count, self.count)), directed=False)
        first = np.full(self.count, self.count)
        np.minimum.at(first, ids[self.rigid:], np.arange(self.rigid, self.count))
        number = np.arange(self.count)
        number[self.rigid:] = first[ids[self.rigid:]]
        number = torch.as_tensor(number, dtype=owner.dtype, device=owner.device)
        return torch.where(owner >= 0, number[owner.clamp_min(0).long()], owner)

    def _join(self, owner, own, weight, solver):
        """Which bodies are parts of a soft object: those of which cells hang."""
        bodies = solver.bodies
        torch.arange(self.count, out=self.group)
        self.carries[:self.rigid].copy_(bodies.hung.carries)
        corners = owner[solver.model.tets[bodies.hung.cells.long()].long()]
        soft = corners.amax(1, keepdim=True).expand_as(corners)  # soft objects come after the bodies
        some = (corners >= 0) & (corners < self.rigid) & (soft >= self.rigid)
        self.group[corners[some].long()] = soft[some].to(torch.int32)
        self.objects.copy_(torch.where(owner >= 0, self.group[owner.clamp_min(0).long()], owner))
        parts = (self.group != torch.arange(self.count, device=self.device)).nonzero().flatten()
        whole = self.group[parts].long()
        with_parts = torch.isin(self.objects, self.group[parts])
        self.kind.masked_fill_(with_parts, 2)  # whatever touches one asks for whole objects
        self.beside_owner.copy_(torch.where(with_parts & (owner >= self.rigid), -1, owner))
        weight = weight.index_add(0, whole, self.t["mass"][parts] / solver.model.config.dt**2)
        reach = self.reach.double()
        reach[whole] = reach[whole].clamp_min(bodies.t["local"].norm(dim=1).max())
        own = finer(units(FASTEST * weight * solver.model.config.dt, 4 * weight, reach), weight, reach)
        self.t["unit"][whole] = own[whole]
        for k in range(2):
            self.t["unit"][:, k].scatter_reduce_(0, whole, self.t["unit"][parts, k], "amin")

    def launch(self, kernel, count, inputs, **options):
        with wp.ScopedStream(warp_stream(self.device), sync_enter=False, sync_exit=False):
            wp.launch(kernel, count, inputs=inputs, device=str(self.device), **options)

    def start(self, solver, x, velocity, planes, pairs, pair_counts, near, running, beside, flags):
        """Before the first iteration of a time step, and after new contact pairs. near becomes 1 if whole objects
        are asked for, else 0. flags: the course's (course.py), if it counts on them, or empty."""
        most = max(len(pairs.vertex_ids), len(pairs.edge_a), self.points)
        stride = max(min(most, THREADS), self.points)
        static, vec, seen = solver.base_energy.static, lambda a: from_torch(a, dtype=wp.vec3), from_torch(self.seen)
        config = solver.model.config
        asks = lambda led, seen: self.launch(_near, stride, [
            from_torch(self.objects), from_torch(self.kind), vec(x), vec(velocity), *map(vec, self.planes(planes)),
            config.body_contact_radius, config.dt, static[1], static[6], *map(from_torch, (
                pairs.vertex_ids, pairs.face_ids, pairs.edge_a, pairs.edge_b, pair_counts)), stride, from_torch(led), seen])
        asks(self.nobody, seen)
        if len(self.led):
            self.loose.fill_(-1.0)
            self.launch(_who_is_led, self.count, [self.struct, from_torch(self.nobody if self.group is None else self.group), self.rigid,
                                                  from_torch(self.led)])
            asks(self.led, from_torch(self.loose))
        self.launch(_start, self.count, [self.struct_beside, from_torch(self.lead), vec(x), seen, from_torch(self.called), config.dt, near, running, beside, from_torch(flags)])
        self.inert.zero_()
        self.launch(_weigh, warps(self.points), [self.struct, near, vec(x)])

    def planes(self, planes):
        return [self.no_planes] * 3 if planes is None else [planes.collision_points, planes.collision_displacement, planes.collision_normals]

    def solve(self, struct, orders, solver, x, start, gradient, planes, pairs, pair_counts):
        """One Newton step of all objects, into struct.step."""
        vec = lambda a: from_torch(a, dtype=wp.vec3)
        energy, config, material = solver.base_energy, solver.model.config, solver.model.material
        body = self.planes(planes)
        most = max(len(pairs.vertex_ids), len(pairs.edge_a), self.points)
        stride = warps(max(min(most, THREADS), self.points))
        friction = material.friction if material.cloth_friction is None else material.cloth_friction
        self.launch(_collect_many if self.many else _collect, stride, [
            struct, vec(x), vec(start), vec(gradient), *map(vec, body), config.body_contact_radius,
            config.body_contact_stiffness, energy.static[1], energy.static[6], from_torch(pairs.vertex_ids),
            from_torch(pairs.face_ids), from_torch(pairs.edge_a), from_torch(pairs.edge_b), config.cloth_contact_radius,
            config.cloth_contact_stiffness, friction, energy.friction_table, config.friction_eps * config.dt,
            solver.config.edge_eps, from_torch(pair_counts), energy._drift_stats_wp, from_torch(pairs.bucket_ends),
            float(pairs.bucket_radius), stride])
        together = self.group is not None and struct is self.struct
        if together:
            joined.gather(self.launch, struct, self.rigid, self.count, config.dt)
        if solver.bodies is not None and solver.bodies.hung is not None:
            solver.bodies.hung.hold(self.launch, struct, solver, x, together)
        self.launch(_newton, MOST, [struct, config.dt, orders, solver.guard.tolerance], block_dim=MOST)
        if together:
            joined.along(self.launch, struct, self.rigid)
        elif self.group is not None:
            solver.bodies.hung.tell(self.launch, solver.guard)

    def step(self, solver, x, start, gradient, planes, snapshot, pair_counts, wanted):
        """An iteration without the network: moves x."""
        vec = lambda a: from_torch(a, dtype=wp.vec3)
        self.solve(self.struct, from_torch(self.no_orders), solver, x, start, gradient, planes, snapshot.contacts, pair_counts)
        if solver.lines is not None:
            solver.lines.stay(self.struct, self.count)
        self.launch(_gently, self.count, [self.struct, from_torch(self.limit), from_torch(self.reach)])
        self.launch(_carry, self.points, [self.struct, self.rigid, vec(x), vec(self.move), from_torch(self.share)])
        dat = solver.dat
        dat.project(snapshot, self.move, x, pair_counts=pair_counts, refresh_out=wanted, relative=True)
        self.launch(_least, self.points, [self.struct.owner, vec(snapshot.reference), vec(x), dat._disp_wp, dat._fractions_wp,
                                          dat.radius, from_torch(self.share)])
        self.launch(_go, self.points, [self.struct, self.rigid, vec(self.move), from_torch(self.share), vec(x)])
        if self.rigid:
            self.launch(_centres_after, self.rigid, [self.struct, self.rigid])

    def is_held(self, due, status, finish, held):
        """held becomes 1 if the time step has ended with whole objects and the limiter cut its last step short."""
        self.launch(_is_held, 1, [due, from_torch(self.share), status, finish, held])

    def keep_speed(self, solver, x, velocity, before, planes, pairs, pair_counts):
        """After the end of such a time step. Without this a body that arrives fast lost most of its momentum: the limiter
        stops it in front of a sheet until the sheet gives way, and its speed is the way that it went."""
        vec, static, config = lambda a: from_torch(a, dtype=wp.vec3), solver.base_energy.static, solver.model.config
        objects, together, came, kept, v, share, move = *map(from_torch, (self.objects, self.together, self.came, self.kept)), vec(velocity), from_torch(self.share), vec(self.move)
        self.links.zero_()
        self.came.zero_()
        stride = max(min(max(len(pairs.vertex_ids), len(pairs.edge_a), self.points), THREADS), self.points)
        self.launch(_links, stride, [objects, vec(x), vec(before), *map(vec, self.planes(planes)), config.body_contact_radius, config.dt,
                                     static[1], static[6], *map(from_torch, (pairs.vertex_ids, pairs.face_ids, pairs.edge_a, pairs.edge_b, pair_counts)),
                                     stride, from_torch(self.links), came])
        self.launch(_groups, 1, [from_torch(self.links), from_torch(self.line), together, came, kept])
        self.launch(_may_keep, self.points, [objects, together, came, move, share, v, config.dt, kept])
        rows = from_torch(self.itself if self.group is None else self.group)
        self.launch(_keep_speed, max(self.points, self.rigid), [self.struct, self.rigid, objects, rows, together, move, share, v, config.dt, kept])

    def beside(self, solver, x, start, gradient, planes, pairs, pair_counts, own, proposal, relative):
        """In an iteration of the network, which wants to move the points by `own`: add to the proposal what is then
        left for whole objects, but no point further than the bound, and the same part for all. Leaves in self.move
        what it added."""
        vec, bodies, orders = lambda a: from_torch(a, dtype=wp.vec3), solver.bodies, solver.guard.orders_wp
        struct = self.struct_beside
        struct.own = vec(own)
        self.solve(struct, orders, solver, x, start, gradient, planes, pairs, pair_counts)
        self.launch(_add, self.points, [struct, self.rigid, vec(x), vec(self.move), vec(self.asked), vec(proposal),
                                        int(relative)])
        if bodies is not None:
            bodies.place(proposal, x if relative else None)


def may_be_stiff(model, piece=None, apart=None):
    """What free_objects finds out about stiffness, on the GPU: that takes 10 ms on the host, which has to wait for the
    mesh. Whether any object is stiff for its weight or nearly so, or cannot be told in ROUNDS. piece, apart: what
    flight.pieces found out in so many."""
    if piece is None:
        piece, apart = pieces(model, ROUNDS)
    weight, pinned = model.vertex_mass.reshape(-1), model.pinned.reshape(-1).to(model.vertex_mass)
    total = lambda of, a: torch.zeros_like(weight).index_add_(0, of, a.to(weight))
    size, mass, held = (total(piece, a) for a in (torch.ones_like(weight), weight, pinned))
    stiff = torch.zeros_like(weight)

    def square(corners, amount, modulus, power):
        of = piece[corners[:, 0].long()]
        cell2 = (total(of, amount) / size.clamp_min(1)).clamp_min(1e-30) ** power
        return total(of, amount * modulus) / mass.clamp_min(1e-30) * model.config.dt**2 / cell2

    if model.tets is not None:
        modulus = 3.0 * (model.tet_material.lame[0] if model.tet_lame is None else model.tet_lame[:, 0])
        if model.tet_stiffness_scale is not None:
            modulus = modulus * model.tet_stiffness_scale
        stiff = square(model.tets, model.tet_volume, modulus, 2 / 3)
    # These sums differ in the last digit from run to run, so ask well before it matters.
    return apart | (torch.where((size >= 4) & (held == 0) & (mass > 0), stiff, 0.0) > 0.9 * STIFF).any()


def finer(unit, weight, reach):
    """units() for objects of weight (mass / dt^2) and reach, with more to a N/m where one is so small that its resistance to a
    turn would round to a few units or none. That of a crumb of foam 5 mm across did: the matrix had nothing on its diagonal
    there, and its points were nowhere after the first solve. What a contact adds still fits: the sums hold 1e9 N/m and more."""
    turn = torch.log2((weight * reach.double() ** 2).clamp_min(1.0e-20))
    few = (turn + torch.log2(unit[:, 1].double()) < COARSE[0]) & (weight > 1.0e-20) & (reach > 0)
    unit[:, 1] = torch.where(few, torch.ldexp(torch.ones_like(turn), (COARSE[1] - turn).ceil().clamp(max=31).int()), unit[:, 1].double()).float()
    return unit


def free_objects(model, bodies=None):
    """The number of the object that each vertex belongs to, the largest first, and -1 for objects with pins and what
    is too small to turn. And of each object the vertex nearest its middle, how far the others are from it, and
    how stiff it is: the square of the cells that a push gets through in one time step."""
    host = lambda a: a.cpu().numpy()
    n, edges = len(model.rest), host(model.edges)
    links = [edges] if model.tets is None else [edges, *(host(model.tets)[:, [0, k]] for k in (1, 2, 3))]
    if model.ties is not None:
        links += [host(model.ties)[:, [0, k]] for k in range(1, 5)]
    a, b = np.concatenate(links).T
    pieces, ids = connected_components(coo_matrix((np.ones(len(a)), (a, b)), (n, n)), directed=False)
    pinned = host(model.pinned)
    size, pins = np.bincount(ids, minlength=pieces), np.bincount(ids, pinned, pieces)
    if bodies is not None and bodies.hung is not None:  # points on bodies are pins only in the model
        on_body = host(bodies.t["owner"]) >= 0
        pins = np.bincount(ids, np.asarray(pinned, bool).reshape(-1) & ~on_body, pieces) + (np.bincount(ids, ~on_body, pieces) == 0)
    free = np.flatnonzero((size >= 4) & (pins == 0))
    order = free[np.argsort(-size[free], kind="stable")]
    number = np.full(pieces, -1)
    number[order] = np.arange(len(order))
    mass, rest = host(model.vertex_mass).reshape(-1).astype(np.float64), host(model.rest).astype(np.float64)
    weight = np.maximum(np.bincount(ids, mass, pieces), 1e-300)
    middle = np.stack([np.bincount(ids, mass * rest[:, k], pieces) for k in range(3)], 1) / weight[:, None]
    far = ((rest - middle[ids]) ** 2).sum(1)
    by = np.lexsort((far, ids))  # each piece's vertices together, the nearest first
    lead = by[np.searchsorted(ids[by], np.arange(pieces))]
    reach = np.zeros(pieces)
    np.maximum.at(reach, ids, np.linalg.norm(rest - rest[lead[ids]], axis=1))
    # Young's modulus times volume over mass, and the volume that a vertex has. Cloth stays as the network leaves it.
    stiff = np.zeros(pieces)
    if model.tets is not None:
        modulus = 3.0 * (model.tet_material.lame[0] if model.tet_lame is None else host(model.tet_lame)[:, 0])
        if model.tet_stiffness_scale is not None:
            modulus = modulus * host(model.tet_stiffness_scale)
        of, volume = ids[host(model.tets)[:, 0]], host(model.tet_volume)
        cell2 = np.maximum(np.bincount(of, volume, pieces) / size, 1e-30) ** (2 / 3)
        stiff = np.bincount(of, volume * modulus, pieces) / weight * model.config.dt**2 / cell2
    return number[ids], lead[order], reach[order], stiff[order]  # stiff: 0 for cloth
