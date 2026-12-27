"""The threads of a woven cloth: each of its two directions holds against a pull by itself, so that cloth is firm along its
threads and easy to shear, as real cloth is.

    warp g(s0) + weft g(s1)     per area at rest

s0 and s1 are how long the threads that lie in a face are now, 1 at rest. With `width` 0 the threads push as well as they
pull, g = (s - 1)^2 / 2. With a `width` they only pull, as a thread does: g is that of a skin that turns firm (firm.py), 0 up
to 1, and its second derivative goes up evenly from 0 to 1 over `width`.

The term stands around the solver's own energy, and only where a cloth has threads. What resists the shear, and a change of
area, is NeDO's own law. Nothing else has to know of it but the straight step (solver/linear.py).
"""
import torch
import warp as wp

from ..sums import Forces, add_force, summed, total
from ..warp_utils import KernelLauncher, warp_stream
from .firm import rise, slope

wp.set_module_options({"enable_backward": False})


@wp.func
def pull(s: float, width: float):
    """g'."""
    return wp.where(width > 0.0, slope(s, 1.0, wp.max(width, 1e-6)), s - 1.0)


@wp.func
def stiffening(s: float, width: float):
    """g''."""
    return wp.where(width > 0.0, rise(s, 1.0, wp.max(width, 1e-6)), 1.0)


@wp.kernel(module="unique")
def _pull(x: wp.array[wp.vec3], faces: wp.array[wp.vec3i], inverse: wp.array[wp.mat22], area: wp.array[float],
          law: wp.array[wp.vec3], forces: Forces):
    f = wp.tid()
    if law[f][0] + law[f][1] <= 0.0:
        return
    ids, d, k = faces[f], inverse[f], law[f]
    a, b = x[ids[1]] - x[ids[0]], x[ids[2]] - x[ids[0]]
    f0, f1 = a * d[0, 0] + b * d[1, 0], a * d[0, 1] + b * d[1, 1]
    s0, s1 = wp.max(wp.length(f0), 1e-6), wp.max(wp.length(f1), 1e-6)
    p0, p1 = area[f] * k[0] * pull(s0, k[2]) / s0 * f0, area[f] * k[1] * pull(s1, k[2]) / s1 * f1
    g1, g2 = p0 * d[0, 0] + p1 * d[0, 1], p0 * d[1, 0] + p1 * d[1, 1]
    add_force(forces, ids[0], -g1 - g2)
    add_force(forces, ids[1], g1)
    add_force(forces, ids[2], g2)


class ThreadEnergy:
    """faces: [F,3]. inverse [F,2,2]: of the edges of each face at rest, laid with the warp along the first axis and the weft
    along the second. area [F] at rest. law [F,3]: N/m along the warp and along the weft, 0 where a face has no threads, and
    `width`. room: a nedo.solver.room.Room, to make the arrays as long as."""

    in_matrix = "threads"  # solver/linear.py

    def __init__(self, base, faces, inverse, area, law, room=None):
        wp.init()
        self.base, self.launcher = base, KernelLauncher()
        self.faces = faces.to(torch.int32).contiguous()
        self.inverse, self.area, self.law = (a.to(torch.float32).contiguous().clone() for a in (inverse, area, law))
        if room is not None:
            from ..solver.room import lengthen

            self.faces = lengthen(self.faces, room.faces, room.idle)
            self.inverse, self.area, self.law = (lengthen(a, room.faces, 0.0) for a in (self.inverse, self.area, self.law))

    def inputs(self):
        return [(self.faces, wp.vec3i), (self.inverse, wp.mat22), (self.area, wp.float32), (self.law, wp.vec3)]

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
        size = (f.square().sum(1) + 1e-24).sqrt()
        law = self.law.to(candidate.dtype)
        width = law[:, 2:].clamp_min(1e-12)
        d = (size - 1).clamp_min(0)
        only = torch.where(d < width, d**3 / (6 * width), d.square() / 2 - width * d / 2 + width.square() / 6)
        g = torch.where(law[:, 2:] > 0, only, (size - 1).square() / 2)
        threads = (self.area.to(candidate.dtype)[:, None] * law[:, :2] * g).sum()
        return energy + threads, dict(terms, threads=threads)
