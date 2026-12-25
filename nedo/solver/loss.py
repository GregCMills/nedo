"""Inner friction of solids: a force against the rate at which cells change their shape.

A wobble dies away by it, and nothing else does. What falls, flies, turns or is led along without changing its shape
feels none. A material gives a viscosity (Model.tet_viscosity, Pa s): its shear modulus times its loss time. So a swing
that shears the cells, f times a second, has pi f times the loss time of critical damping.

It acts before each time step, on the speeds v that points carry over from the last one, by one linear system for all cells:

    (M + dt K) v' = M v        K v: what the cells resist at speeds v

The step then starts from where v' would lead. The network, the straight step (linear.py) and the step of rigid bodies need
not know of it: to them it is a speed like any other. state.velocity stays as it was. What whole objects keep of a speed that
the limiter held back (balance.py, keep_speed) is in there already, so that comes first.

How fast a cell changes shape is told from two shapes that it really had, x and x - dt v: half the difference of their
strains (Green's) over dt. A cell that only turned, however fast, has none. That difference is linear in v, with
the shape half way between the two in it (_shape), so the system is symmetric.

The system is solved with Chebyshev iterations, `sweeps` of them. All that ever changes v is a force between the corners
of one cell, divided by their mass. So each sweep by itself keeps momentum and angular momentum, and stopping early makes the
damping weaker, never a push. The smallest eigenvalue of 1 + dt K / M is 1. The largest is bounded by what each cell can do:
at speeds v of its corners it changes shape by no more than the sum of v g, with g the slopes of its shape functions. For corners
of one size that is the largest eigenvalue of the sum of g g / |g|^2: 4/3 for an even cell, 4 at most for a flat one (_shape, loads).
There are as many sweeps as the mesh at rest asks for, but for its worst cells (WHOLE). Where a cell would go beyond their bound,
as it is flat, squashed or left tiny by a cut, its viscosity is made less until it fits (_fit).

Points of rigid bodies (rigid.py) move as the body does: the forces on them add up to one force and one torque, and its mass
and inertia resist. A body that is led, and pins, are not moved by it. A led body has the speed that it gets in the coming
step, pins the one that they had in the last.

All sums are of whole numbers, so that runs repeat to the bit (nedo/sums.py). A model without viscosity has none of this.
"""
import math

import torch
import warp as wp

from ..sums import Forces, Sum, add_force, from_units, to_units
from ..warp_utils import from_torch, warp_stream
from .rigid import Bodies, spin_speed, turned

wp.set_module_options({"enable_backward": False})

LEFT = 0.01  # share of the damping of slow swings that the sweeps may leave undone
WHOLE = 0.99  # share of the viscosity that has to be left when the worst cells get less
MOST = 40  # sweeps
_FORCE = wp.constant(wp.float64(2.0 ** 40))  # units per N, and per N m


@wp.struct
class Hard:
    """The rigid bodies in this system. v, w: how much faster they move and turn than at first, r: what is left to do,
    d: the last change, each as a speed and a turning speed."""
    mass: wp.array[wp.float64]  # one over it, 0 if the body is led
    inertia: wp.array[wp.mat33d]
    ratio: wp.array[wp.int64]
    sums: wp.array2d[wp.int64]
    v: wp.array[wp.vec3d]
    w: wp.array[wp.vec3d]
    rv: wp.array[wp.vec3d]
    rw: wp.array[wp.vec3d]
    dv: wp.array[wp.vec3d]
    dw: wp.array[wp.vec3d]


@wp.func
def turning(b: Bodies, k: int, q: wp.quatd, spin: wp.vec3d):
    r = wp.quat_to_matrix(q)
    return r * (wp.inverse(b.inertia[k]) * (wp.transpose(r) * spin))


@wp.kernel(module="unique")
def _start_bodies(b: Bodies, h: Hard, dt: wp.float64):
    k = wp.tid()
    zero = wp.vec3d()
    h.rv[k] = zero
    h.rw[k] = zero
    h.dv[k] = zero
    h.dw[k] = zero
    h.v[k] = zero
    h.w[k] = zero
    h.ratio[k] = wp.int64(0)
    if b.held[k] != 0:
        h.mass[k] = wp.float64(0.0)
        h.inertia[k] = wp.mat33d()
        h.v[k] = (b.c_held[k] - b.c[k]) / dt - b.v[k]
        h.w[k] = turning(b, k, b.q_held[k], b.spin_held[k]) - spin_speed(b, k, b.q[k])
        return
    r = wp.quat_to_matrix(b.q[k])
    h.mass[k] = wp.float64(1.0) / b.mass[k]
    h.inertia[k] = r * wp.inverse(b.inertia[k]) * wp.transpose(r)


@wp.kernel(module="unique")
def _start(x: wp.array[wp.vec3], velocity: wp.array[wp.vec3], b: Bodies, h: Hard, bodies: int, dt: float,
           middle: wp.array[wp.vec3], arm: wp.array[wp.vec3], first: wp.array[wp.vec3], v: wp.array[wp.vec3],
           d: wp.array[wp.vec3], r: wp.array[wp.vec3], stiff: wp.array[wp.int64]):
    """The speeds, and where each point was half a step ago."""
    i = wp.tid()
    speed = velocity[i]
    middle[i] = x[i] - 0.5 * dt * speed
    if bodies > 0:
        k = b.owner[i]
        if k >= 0:  # from the body itself: exact, and with what it kept of a speed that was held back
            out, step = wp.vec3d(x[i]) - b.c[k], wp.float64(dt)
            before = wp.quat_rotate(turned(-step * spin_speed(b, k, b.q[k]), wp.quatd(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0), wp.float64(1.0))), out)
            way = b.v[k] + (out - before) / step
            half = out - wp.float64(0.5) * step * way
            arm[i] = wp.vec3(half)
            middle[i] = wp.vec3(b.c[k] + half)
            speed = wp.vec3(way + h.v[k] + wp.cross(h.w[k], half))
    first[i] = speed
    v[i] = speed
    d[i] = speed
    r[i] = wp.vec3(0.0)
    stiff[i] = wp.int64(0)


@wp.func
def between(x: wp.array[wp.vec3], tets: wp.array2d[wp.int32], dm: wp.mat33, t: int):
    o = x[tets[t, 0]]
    return wp.matrix_from_cols(x[tets[t, 1]] - o, x[tets[t, 2]] - o, x[tets[t, 3]] - o) * dm


@wp.func
def together(D: wp.mat33, last: wp.vec3):
    """How much more four corners do together than one of them: the largest eigenvalue of the sum of their directions' squares, or a
    little more. The sum of the three is 4."""
    a = wp.outer(last, last) / wp.max(wp.length_sq(last), 1.0e-30) - 4.0 / 3.0 * wp.identity(3, dtype=wp.float32)
    for i in range(3):
        a += wp.outer(D[i], D[i]) / wp.max(wp.length_sq(D[i]), 1.0e-30)
    return 4.0 / 3.0 + wp.sqrt(2.0 / 3.0 * wp.ddot(a, a))


@wp.kernel(module="unique")
def _shape(x: wp.array[wp.vec3], tets: wp.array2d[wp.int32], dm: wp.array[wp.mat33], viscosity: wp.array[float],
           shape: wp.array[wp.mat33], stiff: wp.array[wp.int64]):
    """Each cell's deformation half way through the last step, times the root of 2 viscosity times volume, and
    how much each corner resists at most."""
    t = wp.tid()
    if viscosity[t] == 0.0:
        shape[t] = wp.mat33(0.0)
        return
    F = between(x, tets, dm[t], t)
    C = wp.transpose(F) * F
    # A stretched cell would resist by the square of its stretch more. It is held to that of one at rest.
    size = 3.0 / wp.max(3.0, wp.trace(C)) * viscosity[t]
    if not wp.isfinite(size):
        size = 0.0
    shape[t] = wp.sqrt(size) * F
    longest = float(0.0)
    for i in range(3):
        longest = wp.max(longest, wp.abs(C[i, 0]) + wp.abs(C[i, 1]) + wp.abs(C[i, 2]))
    D, last = dm[t], wp.vec3(0.0)
    for i in range(3):
        last -= D[i]
    size *= longest * together(D, last)
    for i in range(3):
        wp.atomic_add(stiff, tets[t, i + 1], to_units(size * wp.length_sq(D[i])))
    wp.atomic_add(stiff, tets[t, 0], to_units(size * wp.length_sq(last)))


@wp.kernel(module="unique")
def _hold_bodies(index: wp.array[wp.int32], owner: wp.array[wp.int32], arm: wp.array[wp.vec3], stiff: wp.array[wp.int64], h: Hard):
    """How much the cells on a body can slow it at most, for its mass and inertia."""
    i = index[wp.tid()]
    k = owner[i]
    if stiff[i] == wp.int64(0):
        return
    out = wp.vec3d(arm[i])
    rate = h.mass[k]
    for j in range(3):
        axis = wp.vec3d()
        axis[j] = wp.float64(1.0)
        turn = wp.cross(out, axis)
        rate += wp.dot(turn, h.inertia[k] * turn)
    wp.atomic_add(h.ratio, k, wp.int64(wp.rint(wp.float64(from_units(stiff[i])) * rate * _FORCE)))


@wp.kernel(module="unique")
def _fit(tets: wp.array2d[wp.int32], shape: wp.array[wp.mat33], stiff: wp.array[wp.int64], light: wp.array[float],
         owner: wp.array[wp.int32], h: Hard, most: float):
    """Less viscosity for a cell of which a corner would go beyond the bound. most: over dt."""
    t = wp.tid()
    share = float(1.0)
    for j in range(4):
        i = tets[t, j]
        rate = from_units(stiff[i]) * light[i]
        if owner.shape[0] > 0 and owner[i] >= 0:
            rate = float(wp.float64(h.ratio[owner[i]]) / _FORCE)
        if rate > most:
            share = wp.min(share, most / rate)
    if share < 1.0:
        shape[t] = wp.sqrt(share) * shape[t]


@wp.kernel(module="unique")
def _resist(d: wp.array[wp.vec3], tets: wp.array2d[wp.int32], dm: wp.array[wp.mat33], shape: wp.array[wp.mat33], forces: Forces):
    """What the cells resist at speeds d."""
    t = wp.tid()
    F = shape[t]
    if F[0, 0] == 0.0 and wp.ddot(F, F) == 0.0:
        return
    rate = wp.transpose(F) * between(d, tets, dm[t], t)
    P = 0.5 * F * (rate + wp.transpose(rate)) * wp.transpose(dm[t])
    a, b, c = wp.vec3(P[0, 0], P[1, 0], P[2, 0]), wp.vec3(P[0, 1], P[1, 1], P[2, 1]), wp.vec3(P[0, 2], P[1, 2], P[2, 2])
    add_force(forces, tets[t, 0], -a - b - c)
    add_force(forces, tets[t, 1], a)
    add_force(forces, tets[t, 2], b)
    add_force(forces, tets[t, 3], c)


@wp.func
def total(forces: Forces, i: int):
    t = forces.total[i]
    out = wp.vec3d(wp.float64(t[0]), wp.float64(t[1]), wp.float64(t[2])) / _FORCE
    if forces.spilled[0] != 0:
        out += wp.vec3d(forces.large[i])
    return out


@wp.kernel(module="unique")
def _gather(index: wp.array[wp.int32], owner: wp.array[wp.int32], arm: wp.array[wp.vec3], forces: Forces, h: Hard):
    i = index[wp.tid()]
    f = total(forces, i)
    if wp.length_sq(f) == wp.float64(0.0):
        return
    turn = wp.cross(wp.vec3d(arm[i]), f)
    for j in range(3):
        wp.atomic_add(h.sums, owner[i], j, wp.int64(wp.rint(f[j] * _FORCE)))
        wp.atomic_add(h.sums, owner[i], 3 + j, wp.int64(wp.rint(turn[j] * _FORCE)))


@wp.kernel(module="unique")
def _sweep_bodies(h: Hard, dt: wp.float64, take: wp.float64, keep: wp.float64, gain: wp.float64):
    k = wp.tid()
    s = wp.vec3d(wp.float64(h.sums[k, 0]), wp.float64(h.sums[k, 1]), wp.float64(h.sums[k, 2])) / _FORCE
    t = wp.vec3d(wp.float64(h.sums[k, 3]), wp.float64(h.sums[k, 4]), wp.float64(h.sums[k, 5])) / _FORCE
    for j in range(6):
        h.sums[k, j] = wp.int64(0)
    if h.mass[k] == wp.float64(0.0):
        return
    h.rv[k] = h.rv[k] - take * h.dv[k] - dt * h.mass[k] * s
    h.rw[k] = h.rw[k] - take * h.dw[k] - dt * (h.inertia[k] * t)
    h.dv[k] = keep * h.dv[k] + gain * h.rv[k]
    h.dw[k] = keep * h.dw[k] + gain * h.rw[k]
    h.v[k] = h.v[k] + h.dv[k]
    h.w[k] = h.w[k] + h.dw[k]


@wp.kernel(module="unique")
def _sweep(light: wp.array[float], owner: wp.array[wp.int32], arm: wp.array[wp.vec3], h: Hard, forces: Forces,
           dt: float, take: float, keep: float, gain: float, r: wp.array[wp.vec3], d: wp.array[wp.vec3], v: wp.array[wp.vec3]):
    """take: 0 in the first sweep, in which d is still the speed itself."""
    i = wp.tid()
    if owner.shape[0] > 0 and owner[i] >= 0:
        k = owner[i]
        d[i] = wp.vec3(h.dv[k] + wp.cross(h.dw[k], wp.vec3d(arm[i])))
    elif light[i] == 0.0:
        d[i] = wp.vec3(0.0)
    else:
        r[i] = r[i] - take * d[i] - dt * light[i] * wp.vec3(total(forces, i))
        d[i] = take * keep * d[i] + gain * r[i]
        v[i] = v[i] + d[i]
    forces.total[i] = wp.vec3l(wp.int64(0), wp.int64(0), wp.int64(0))
    if forces.spilled[0] != 0:
        forces.large[i] = wp.vec3(0.0)


@wp.kernel(module="unique")
def _shift(light: wp.array[float], first: wp.array[wp.vec3], v: wp.array[wp.vec3], step: float, out: wp.array[wp.vec3]):
    i = wp.tid()
    if light[i] != 0.0:
        out[i] = out[i] + step * (v[i] - first[i])


@wp.kernel(module="unique")
def _shift_bodies(b: Bodies, h: Hard):
    """before as well: to what looks at how a body was pushed in the last step this is no push."""
    k = wp.tid()
    if h.mass[k] == wp.float64(0.0):
        return
    r = wp.quat_to_matrix(b.q[k])
    b.v[k] = b.v[k] + h.v[k]
    b.before[k] = b.before[k] + h.v[k]
    b.spin[k] = b.spin[k] + r * (b.inertia[k] * (wp.transpose(r) * h.w[k]))


def loads(model):
    """For each point at rest, how much faster than its own inertia it may be slowed by its cells: dt times what they resist at
    most (as in _shape) over its mass. 0 for one that is not free."""
    slope = model.tet_dm_inverse
    slope = torch.cat((-slope.sum(1, keepdim=True), slope), 1)
    size = slope.square().sum(2)
    off = torch.einsum("tai,taj,ta->tij", slope, slope, 1 / size.clamp_min(1e-30)) - 4 / 3 * torch.eye(3, device=slope.device)
    together = 4 / 3 + (2 / 3 * off.square().sum((1, 2))).sqrt()
    each = 2 * (model.tet_viscosity * model.tet_volume * together)[:, None] * size
    # Whole numbers here, too: the number of sweeps follows from this.
    units = (each.double() * 2.0 ** 40).round().long()
    light = lightness(model)
    out = torch.zeros(len(light), dtype=torch.int64, device=light.device).index_add_(0, model.tets.long().flatten(), units.flatten())
    return model.config.dt * (out.double() * 2.0 ** -40) * light


def kept(model, most, load):
    """The share of the viscosity that is left where no point may be slowed by more than `most`. It waits for the GPU."""
    each = (model.tet_viscosity * model.tet_volume).double()
    share = (most / load.clamp_min(1e-30)).clamp_max(1.0)[model.tets.long()].amin(1)
    return float((share * each).sum() / each.sum().clamp_min(1e-30))


def lightness(model):
    """One over the mass of each point that moves by itself, else 0."""
    mass = model.vertex_mass.reshape(-1)
    return torch.where((mass > 0) & ~model.pinned.reshape(-1), 1 / mass.clamp_min(1e-30), 0.0).float()


def sweeps_for(model):
    """How many sweeps the mesh at rest needs, up to MOST."""
    load = loads(model)
    return next((k for k in range(2, MOST) if kept(model, most_for(k), load) >= WHOLE), MOST)


def most_for(sweeps):
    """How far eigenvalues may go beyond 1 for so many sweeps to leave no more than LEFT undone."""
    return 2 / (math.cosh(math.acosh(1 / LEFT) / sweeps) - 1)


class Loss:
    """For one solver whose model has viscosity. Captured graphs hold the addresses of its arrays."""

    def __init__(self, solver, sweeps=None):
        model = solver.model
        n, cells, self.device = len(model.rest), len(model.tets), model.rest.device
        self.n, self.cells = n, cells
        self.sweeps = sweeps or sweeps_for(model)
        self.most = most_for(self.sweeps)
        make = lambda *shape, dtype=torch.float32: torch.zeros(shape, dtype=dtype, device=self.device)
        self.light, self.viscosity, self.shape, self.stiff = make(n), make(cells), make(cells, 3, 3), make(n, dtype=torch.int64)
        self.middle, self.arm, self.first, self.v, self.d, self.r = (make(n, 3) for _ in range(6))
        self.sum = Sum(n, self.device)
        self.hard, self.t = None, None
        self.none = make(0, dtype=torch.int32)
        self.fit(solver)

    def fit(self, solver):
        """Take the solver's mesh."""
        model = solver.model
        self.light.copy_(lightness(model))
        self.viscosity.copy_(2 * model.tet_viscosity * model.tet_volume)

    def share(self, model):
        """How much of the viscosity that was asked for the mesh at rest has. It waits for the GPU."""
        return kept(model, self.most, loads(model))

    def _bodies(self, count):
        """Room for the rigid bodies, once it is known that there are some."""
        if self.t is None or len(self.t["mass"]) != count:
            double = lambda *shape: torch.zeros(shape, dtype=torch.float64, device=self.device)
            whole = lambda *shape: torch.zeros(shape, dtype=torch.int64, device=self.device)
            self.t = dict(mass=double(count), inertia=double(count, 3, 3), ratio=whole(count), sums=whole(count, 6),
                          **{k: double(count, 3) for k in ("v", "w", "rv", "rw", "dv", "dw")})
            self.hard = Hard()
            for k, a in self.t.items():
                kind = wp.mat33d if k == "inertia" else wp.vec3d if a.dim() == 2 and k != "sums" else None
                setattr(self.hard, k, from_torch(a, dtype=kind))
        return self.hard

    def launch(self, kernel, count, inputs):
        with wp.ScopedStream(warp_stream(self.device), sync_enter=False, sync_exit=False):
            wp.launch(kernel, count, inputs=inputs, device=str(self.device))

    @torch.no_grad()
    def act(self, solver, x, velocity, damping, targets):
        """Before a time step from x with these speeds: move each of targets, where the points would get without inner
        friction, to where they get with it, and change the speeds of the rigid bodies. damping: what the air leaves of a speed."""
        vec, dt, built = lambda a: from_torch(a, dtype=wp.vec3), solver.model.config.dt, solver.built_in
        bodies = solver.bodies
        # Those of a body without cells on it do not matter here.
        hung = bodies is not None and bodies.hung is not None
        count = bodies.count if hung else 0
        hard = self._bodies(count) if hung else Hard()
        struct, owner = (bodies.struct, from_torch(bodies.t["owner"])) if hung else (Bodies(), from_torch(self.none))
        tets, dm, light, forces = built._tets_wp, built._dm_inv_wp, from_torch(self.light), self.sum.forces
        shape, stiff, arm, d, r, v, first = from_torch(self.shape, dtype=wp.mat33), from_torch(self.stiff), *map(vec, (self.arm, self.d, self.r, self.v, self.first))
        if hung:
            self.launch(_start_bodies, count, [struct, hard, dt])
        self.launch(_start, self.n, [vec(x), vec(velocity), struct, hard, count, dt, vec(self.middle), arm, first, v, d, r, stiff])
        self.launch(_shape, self.cells, [vec(self.middle), tets, dm, from_torch(self.viscosity), shape, stiff])
        if hung:
            index = from_torch(bodies.t["index"])
            self.launch(_hold_bodies, bodies.points, [index, owner, arm, stiff, hard])
        self.launch(_fit, self.cells, [tets, shape, stiff, light, owner, hard, self.most / dt])
        middle, half = 1 + self.most / 2, self.most / 2
        last = half / middle
        take, keep, gain = 0.0, 0.0, 1 / middle
        for _ in range(self.sweeps):
            self.launch(_resist, self.cells, [d, tets, dm, shape, forces])
            if hung:
                self.launch(_gather, bodies.points, [index, owner, arm, forces, hard])
                self.launch(_sweep_bodies, count, [hard, dt, take, keep, gain])
            self.launch(_sweep, self.n, [light, owner, arm, hard, forces, dt, take, keep, gain, r, d, v])
            following = 1 / (2 * middle / half - last)
            take, keep, gain, last = 1.0, following * last, 2 * following / half, following
        for out in {id(a): a for a in targets}.values():
            self.launch(_shift, self.n, [light, first, v, dt * damping, vec(out)])
        if hung:
            self.launch(_shift_bodies, count, [struct, hard])
