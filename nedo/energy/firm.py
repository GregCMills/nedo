"""A skin that turns firm: what it resists beyond NeDO's own law once it is stretched far enough, as real skin does.

    3 (firm - modulus) (g(s0) + g(s1)) per area at rest

s0 and s1 are how far a face is stretched along its two main directions, each for itself: a strip that is pulled one way
turns firm that way, and does not have to grow in area for it. g is 0 up to `start`. Its second derivative goes up evenly
from 0 to 1 over the next `width`, and stays there. So g has no jump up to there, and as it never curves down, a face never
gives in more and more: all six stiffnesses below are 0 or more.

The term stands around the solver's own energy, and only where a skin asks for it. Nothing else has to know of it but the
straight step (solver/linear.py) and the bodies on which a skin hangs (solver/hung_skin.py).
"""
import torch
import warp as wp

from ..sums import Forces, add_force, summed, total
from ..warp_utils import KernelLauncher, warp_stream

wp.set_module_options({"enable_backward": False})


@wp.struct
class Stretch:
    """A face along its two main directions."""
    cos: float  # these axes at rest, turned from those of the face
    sin: float
    size: wp.vec2  # how far each is stretched
    first: wp.vec3  # where each points now, at right angles
    second: wp.vec3


@wp.func
def stretched(f0: wp.vec3, f1: wp.vec3):
    out = Stretch()
    angle = 0.5 * wp.atan2(2.0 * wp.dot(f0, f1), wp.dot(f0, f0) - wp.dot(f1, f1))
    out.cos = wp.cos(angle)
    out.sin = wp.sin(angle)
    g0, g1 = out.cos * f0 + out.sin * f1, out.cos * f1 - out.sin * f0
    out.size = wp.vec2(wp.max(wp.length(g0), 1e-6), wp.max(wp.length(g1), 1e-6))
    out.first = g0 / out.size[0]
    out.second = g1 / out.size[1]
    return out


@wp.func
def slope(s: float, start: float, width: float):
    """g', the pull."""
    d = wp.max(s - start, 0.0)
    return wp.where(d < width, 0.5 * d * d / width, d - 0.5 * width)


@wp.func
def rise(s: float, start: float, width: float):
    """g'', the stiffness."""
    return wp.clamp((s - start) / width, 0.0, 1.0)


@wp.func
def far_enough(f0: wp.vec3, f1: wp.vec3, law: wp.vec3):
    """Whether a face can be past the turn at all."""
    return law[0] > 0.0 and wp.dot(f0, f0) + wp.dot(f1, f1) > law[1] * law[1]


@wp.func
def six_ways(size: wp.vec2, law: wp.vec3):
    """How stiff a face is, times its area at rest: stretch along each direction, the two shears in its plane (as `same` and
    `turned` of sheet in solver/linear.py), and out of the plane for each direction."""
    s0, s1 = size[0], size[1]
    p0, p1 = slope(s0, law[1], law[2]), slope(s1, law[1], law[2])
    k0, k1 = rise(s0, law[1], law[2]), rise(s1, law[1], law[2])
    apart = s0 - s1
    same = 0.5 * (k0 + k1)
    if wp.abs(apart) > 1e-3 * law[2]:
        same = wp.max((p0 - p1) / apart, 0.0)
    return wp.spatial_vector(k0, k1, same, (p0 + p1) / (s0 + s1), p0 / s0, p1 / s1) * law[0]


@wp.kernel(module="unique")
def _pull(x: wp.array[wp.vec3], faces: wp.array[wp.vec3i], inverse: wp.array[wp.mat22], law: wp.array[wp.vec3], forces: Forces):
    f = wp.tid()
    ids, d = faces[f], inverse[f]
    a, b = x[ids[1]] - x[ids[0]], x[ids[2]] - x[ids[0]]
    f0, f1 = a * d[0, 0] + b * d[1, 0], a * d[0, 1] + b * d[1, 1]
    if not far_enough(f0, f1, law[f]):
        return
    s = stretched(f0, f1)
    q0 = law[f][0] * slope(s.size[0], law[f][1], law[f][2]) * s.first
    q1 = law[f][0] * slope(s.size[1], law[f][1], law[f][2]) * s.second
    p0, p1 = s.cos * q0 - s.sin * q1, s.sin * q0 + s.cos * q1
    g1, g2 = p0 * d[0, 0] + p1 * d[0, 1], p0 * d[1, 0] + p1 * d[1, 1]
    add_force(forces, ids[0], -g1 - g2)
    add_force(forces, ids[1], g1)
    add_force(forces, ids[2], g2)


class FirmEnergy:
    """faces: [F,3]. inverse: of the edges of each at rest, as Model.dm_inverse. stiffness [F]: 3 (firm - modulus) times the area
    at rest, 0 where a face does not turn firm. start, width [F]: the stretch, 1 at rest, at which it begins to, and over how
    much more it does. room: a nedo.solver.room.Room, to make the arrays as long as."""

    in_matrix = "firm"  # solver/linear.py

    def __init__(self, base, faces, inverse, stiffness, start, width, room=None):
        wp.init()
        self.base, self.launcher = base, KernelLauncher()
        self.faces = faces.to(torch.int32).contiguous()
        self.inverse = inverse.contiguous()
        self.law = torch.stack((stiffness, start, width), 1).to(inverse).contiguous()
        if room is not None:
            from ..solver.room import lengthen

            self.faces = lengthen(self.faces, room.faces, room.idle)
            self.inverse, self.law = (lengthen(a, room.faces, 0.0) for a in (self.inverse, self.law))

    def inputs(self):
        return [(self.faces, wp.vec3i), (self.inverse, wp.mat22), (self.law, wp.vec3)]

    @torch.no_grad()
    @summed
    def gradient(self, candidate, *args, **kw):
        gradient = self.base.gradient(candidate, *args, **kw)
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            self.launcher.launch(_pull, len(self.faces), [(candidate, wp.vec3), *self.inputs(), total()])
        return gradient

    def evaluate(self, candidate, *args, **kw):
        """The matching energy, in plain differentiable PyTorch."""
        energy, terms = self.base.evaluate(candidate, *args, **kw)
        a, b, c = candidate[self.faces.long()].unbind(1)
        f = torch.stack((b - a, c - a), 2) @ self.inverse.to(candidate.dtype)
        square = f.transpose(1, 2) @ f
        middle, half = 0.5 * (square[:, 0, 0] + square[:, 1, 1]), 0.5 * (square[:, 0, 0] - square[:, 1, 1])
        apart = (half.square() + square[:, 0, 1].square() + 1e-24).sqrt()
        size = torch.stack((middle + apart, (middle - apart).clamp_min(1e-12)), 1).sqrt()
        stiffness, start, width = self.law.to(candidate.dtype)[:, :, None].unbind(1)
        d, width = (size - start).clamp_min(0), width.clamp_min(1e-12)
        g = torch.where(d < width, d**3 / (6 * width), d.square() / 2 - width * d / 2 + width.square() / 6)
        firm = (stiffness * g).sum()
        return energy + firm, dict(terms, firm=firm)
