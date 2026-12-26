"""Fibres within a solid that are slack at first and pull taut once it is stretched far enough, as thin sheets of
connective tissue, threads in rubber or in a filling do.

    stiffness (g(s0) + g(s1) + g(s2)) per volume at rest

s0, s1 and s2 are how far a cell is stretched along its three main directions, each for itself. g is that of a skin that
turns firm (firm.py): 0 up to `start`, and its second derivative goes up evenly from 0 to 1 over the next `width`, and stays
there. So nothing is pushed back that is pressed together, nothing jumps, and as g never curves down, none of the nine ways
in which a cell can deform is ever less than 0. The linear solve (solver/linear.py) has them as they are.

The term stands around the solver's own energy, and only where a material asks for it. Nothing else has to know of it but the
straight step and the bodies on which cells hang (solver/hung_fibre.py). It remembers nothing from one iteration to the next.
"""
import torch
import warp as wp

from ..sums import Forces, add_force, summed, total
from ..warp_utils import KernelLauncher, warp_stream
from .firm import rise, slope

wp.set_module_options({"enable_backward": False})


@wp.struct
class Drawn:
    """A cell along its three main directions: how far each is stretched, and where they point at rest and now, in columns."""
    size: wp.vec3
    rest: wp.mat33
    now: wp.mat33


@wp.func
def taut(F: wp.mat33, law: wp.vec3):
    """Whether any direction is stretched beyond the start: if start^2 - F^T F is not positive in all of them (Sylvester)."""
    if law[0] <= 0.0:
        return False
    f0, f1, f2 = wp.vec3(F[0, 0], F[1, 0], F[2, 0]), wp.vec3(F[0, 1], F[1, 1], F[2, 1]), wp.vec3(F[0, 2], F[1, 2], F[2, 2])
    most = law[1] * law[1]
    a, b, c = most - wp.dot(f0, f0), most - wp.dot(f1, f1), most - wp.dot(f2, f2)
    d, e, f = wp.dot(f0, f1), wp.dot(f0, f2), wp.dot(f1, f2)
    second = a * b - d * d
    return not (a > 0.0 and second > 0.0 and c * second - (a * f * f + 2.0 * d * e * f + b * e * e) > 0.0)


@wp.func
def drawn(F: wp.mat33):
    U, S, V = wp.svd3(F)
    out = Drawn()
    out.rest = V
    for k in range(3):
        v = wp.vec3(V[0, k], V[1, k], V[2, k])
        u = wp.vec3(U[0, k], U[1, k], U[2, k])
        if S[k] < 0.0:  # a cell turned over: only how long it is counts
            u = -u
        out.size[k] = wp.length(F * v)
        for i in range(3):
            out.now[i, k] = u[i]
    return out


@wp.func
def pair_ways(s0: float, s1: float, law: wp.vec3):
    """How stiff a cell is against the two shears between two of its main directions, times its volume: that which slants
    them, and that which turns one against the other."""
    p0, p1 = slope(s0, law[1], law[2]), slope(s1, law[1], law[2])
    same = 0.5 * (rise(s0, law[1], law[2]) + rise(s1, law[1], law[2]))
    if wp.abs(s0 - s1) > 1e-3 * law[2]:
        same = wp.max((p0 - p1) / (s0 - s1), 0.0)
    return wp.vec2(same, (p0 + p1) / wp.max(s0 + s1, 1e-6)) * law[0]


@wp.kernel(module="unique")
def _pull(x: wp.array[wp.vec3], tets: wp.array[wp.vec4i], inverse: wp.array[wp.mat33], law: wp.array[wp.vec3], forces: Forces):
    c = wp.tid()
    if law[c][0] <= 0.0:
        return
    t, d = tets[c], inverse[c]
    o = x[t[0]]
    F = wp.matrix_from_cols(x[t[1]] - o, x[t[2]] - o, x[t[3]] - o) * d
    if not taut(F, law[c]):
        return
    s = drawn(F)
    P = wp.mat33(0.0)
    for k in range(3):
        p = law[c][0] * slope(s.size[k], law[c][1], law[c][2])
        if p > 0.0:
            v = wp.vec3(s.rest[0, k], s.rest[1, k], s.rest[2, k])
            P += wp.outer(F * v, v) * (p / s.size[k])
    g1, g2, g3 = P * d[0], P * d[1], P * d[2]
    add_force(forces, t[0], -(g1 + g2 + g3))
    add_force(forces, t[1], g1)
    add_force(forces, t[2], g2)
    add_force(forces, t[3], g3)


class FibreEnergy:
    """tets: [T,4], all cells of the model. inverse: of the edges of each at rest, in columns, as Model.tet_dm_inverse.
    stiffness [T]: Pa times the volume at rest, 0 where a cell has no fibres. start, width [T]: the stretch, 1 at rest, at
    which they begin to pull, and over how much more they get to their full stiffness. room: a nedo.solver.room.Room, to make
    the arrays as long as."""

    in_matrix = "fibre"  # solver/linear.py

    def __init__(self, base, tets, inverse, stiffness, start, width, room=None):
        wp.init()
        self.base, self.launcher = base, KernelLauncher()
        self.tets = tets.to(torch.int32).contiguous()
        self.inverse = inverse.contiguous()
        self.law = torch.stack((stiffness, start, width), 1).to(inverse).contiguous()
        if room is not None:
            from ..solver.room import lengthen

            self.tets = lengthen(self.tets, room.tets, room.idle)
            self.inverse, self.law = (lengthen(a, room.tets, 0.0) for a in (self.inverse, self.law))

    def inputs(self):
        return [(self.tets, wp.vec4i), (self.inverse, wp.mat33), (self.law, wp.vec3)]

    @torch.no_grad()
    @summed
    def gradient(self, candidate, *args, **kw):
        gradient = self.base.gradient(candidate, *args, **kw)
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            self.launcher.launch(_pull, len(self.tets), [(candidate, wp.vec3), *self.inputs(), total()])
        return gradient

    def evaluate(self, candidate, *args, **kw):
        """The matching energy, in plain differentiable PyTorch."""
        energy, terms = self.base.evaluate(candidate, *args, **kw)
        q = candidate[self.tets.long()]
        size = torch.linalg.svdvals((q[:, 1:] - q[:, :1]).transpose(1, 2) @ self.inverse.to(candidate.dtype))
        stiffness, start, width = self.law.to(candidate.dtype)[:, :, None].unbind(1)
        d, width = (size - start).clamp_min(0), width.clamp_min(1e-12)
        g = torch.where(d < width, d**3 / (6 * width), d.square() / 2 - width * d / 2 + width.square() / 6)
        fibres = (stiffness * g).sum()
        return energy + fibres, dict(terms, fibres=fibres)
