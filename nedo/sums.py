"""Sums of forces that do not depend on the order in which the GPU's threads finish.

Adding floats in another order gives another last digit, and a simulation makes that visible.
Adding whole numbers does not. So every part of a force is written as a multiple of 2**-40 N in
an int64 and added with an integer atomic, and the total becomes a float once, after the last term.

Decorate a term's `gradient` with `summed`. Inside it, add with `add` (PyTorch), or in a Warp
kernel with `add_force(forces, vertex, force)`, where `forces` is what `total()` returns. Of summed
terms right around each other the outermost converts, so what `base.gradient` returns inside a
summed term is not yet complete. A term without `summed` always gets complete forces.

A part of 8192 N or more, or one that is not a number, cannot be written that way. It goes into a
float sum beside the integers and is counted in `spilled`: nothing wraps or gets lost, but where
two of them meet on one vertex the order counts again.
"""
import functools
import math

import torch
import warp as wp

from .warp_utils import KernelLauncher, _to_warp_arg, from_torch, warp_stream

wp.set_module_options({"enable_backward": False})

BITS = 40
LIMIT = 2.0 ** (53 - BITS)  # N: 1024 parts of this size on one vertex still fit
_SCALE = wp.constant(2.0 ** BITS)
_UNIT = wp.constant(2.0 ** -BITS)
_LIMIT = wp.constant(LIMIT)


@wp.struct
class Forces:
    total: wp.array[wp.vec3l]
    large: wp.array[wp.vec3]
    spilled: wp.array[int]


@wp.func
def add_force(forces: Forces, vertex: int, force: wp.vec3):
    # Three comparisons, because the largest of a number and NaN is the number.
    if wp.abs(force[0]) < _LIMIT and wp.abs(force[1]) < _LIMIT and wp.abs(force[2]) < _LIMIT:
        wp.atomic_add(forces.total, vertex, wp.vec3l(
            wp.int64(wp.rint(force[0] * _SCALE)),
            wp.int64(wp.rint(force[1] * _SCALE)),
            wp.int64(wp.rint(force[2] * _SCALE))))
    else:
        wp.atomic_add(forces.large, vertex, force)
        wp.atomic_add(forces.spilled, 0, 1)


@wp.func
def to_units(share: float):
    """For sums that are not forces: a share of a rest value, held within 8192 times that value."""
    return wp.int64(wp.rint(wp.clamp(share, -_LIMIT, _LIMIT) * _SCALE))


@wp.func
def from_units(units: wp.int64):
    return float(units) * _UNIT


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _add(ids: wp.array[wp.int64], values: wp.array[wp.vec3], forces: Forces):
    i = wp.tid()
    add_force(forces, int(ids[i]), values[i])


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _convert(forces: Forces, gradient: wp.array[wp.vec3]):
    """Add the total to the gradient and leave the sum at zero for the next one."""
    i = wp.tid()
    t = forces.total[i]
    force = wp.vec3(float(t[0]), float(t[1]), float(t[2])) * _UNIT
    forces.total[i] = wp.vec3l(wp.int64(0), wp.int64(0), wp.int64(0))
    if forces.spilled[0] != 0:
        force += forces.large[i]
        forces.large[i] = wp.vec3(0.0)
    gradient[i] += force


_spilled = {}  # one counter per device, for all sums since the program started


class Sum:
    """The buffers for one set of vertices. They stay where they are: captured graphs hold their addresses."""

    def __init__(self, count, device):
        wp.init()
        self.count, self.launcher = count, KernelLauncher()
        self.total = torch.zeros((count, 3), dtype=torch.int64, device=device)
        self.large = torch.zeros((count, 3), dtype=torch.float32, device=device)
        self.forces = Forces()
        self.forces.total = from_torch(self.total, dtype=wp.vec3l)
        self.forces.large = from_torch(self.large, dtype=wp.vec3)
        self.forces.spilled = from_torch(counter_of_spills(self.total.device))

    def launch(self, kernel, count, inputs):
        if self.total.device.type == "cpu":
            wp.launch(kernel, count, inputs=[_to_warp_arg(value) for value in inputs], device="cpu")
            return
        with wp.ScopedStream(warp_stream(self.total.device), sync_enter=False, sync_exit=False):
            self.launcher.launch(kernel, count, inputs, device=str(self.total.device))

    def add_to(self, gradient):
        """Add the total to a gradient, a tensor or a Warp array, and start again at zero."""
        if isinstance(gradient, torch.Tensor):
            gradient = (gradient, wp.vec3)
        self.launch(_convert, self.count, [self.forces, gradient])

    def clear(self):
        self.total.zero_()
        self.large.zero_()


_open = []  # of each gradient being computed: its sum (None: added as floats), its term, its positions


def summed(gradient):
    """Decorates the `gradient` method of an energy term: gradient(self, candidate, ...).

    The term shares the sum of the summed term right around it, whose `base` it is. Called in any
    other way, also through a term without `summed`, it returns complete forces: such a term may do
    with them what it likes."""

    @functools.wraps(gradient)
    def run(self, candidate, *args, **kwargs):
        around, term, positions = _open[-1] if _open else (None, None, None)
        if around is not None and candidate is positions and getattr(term, "base", None) is self:
            _open.append((around, self, candidate))
            try:
                return gradient(self, candidate, *args, **kwargs)
            finally:
                _open.pop()
        own = None
        if candidate.dtype == torch.float32:
            own = self.__dict__.get("_sum")
            if own is None or own.count != len(candidate) or own.total.device != candidate.device:
                own = self._sum = Sum(len(candidate), candidate.device)
        _open.append((own, self, candidate))
        try:
            result = gradient(self, candidate, *args, **kwargs)
        except BaseException:
            if own is not None:
                own.clear()
            raise
        finally:
            _open.pop()
        if own is not None:
            own.add_to(result)
        return result

    return run


def total():
    """The open sum as the struct that `add_force` takes."""
    return _open[-1][0].forces


def add(gradient, ids, values):
    """gradient.index_add_(0, ids, values), into the open sum if there is one."""
    own = _open[-1][0] if _open else None
    if own is None:
        return gradient.index_add_(0, ids, values)
    own.launch(_add, len(ids), [ids, (values.contiguous(), wp.vec3), own.forces])
    return gradient


def sum_by(count, ids, values):
    """torch.zeros(count, ...).index_add_(0, ids, values) in every step, for values within 8192:
    shares of a rest value, positions in metres. Values that need a gradient are added as floats."""
    shape = (count, *values.shape[1:])
    if values.dtype != torch.float32 or values.requires_grad:
        return values.new_zeros(shape).index_add_(0, ids, values)
    units = (values.clamp(-LIMIT, LIMIT) * 2.0 ** BITS).round().long()
    return units.new_zeros(shape).index_add_(0, ids, units).to(values.dtype) * 2.0 ** -BITS


def add_once(out, ids, values):
    """out.index_add_(0, ids, values) for sums made once, such as masses: values of any size. It
    waits for the GPU to find the largest one and chooses the unit so that nothing can overflow."""
    peak = float(values.abs().max()) if values.numel() else 0.0
    if not 0.0 < peak < math.inf:
        return out.index_add_(0, ids, values)
    unit = 2.0 ** (math.frexp(peak)[1] + math.frexp(len(ids))[1] - 62)
    units = (values.double() / unit).round().long()
    units = torch.zeros(out.shape, dtype=torch.int64, device=out.device).index_add_(0, ids, units)
    return out.add_((units.double() * unit).to(out.dtype))


def counter_of_spills(device):
    """What spilled() adds up of this device."""
    if device not in _spilled:
        _spilled[device] = torch.zeros(1, dtype=torch.int32, device=device)
    return _spilled[device]


def spilled():
    """How many parts of forces did not fit the integers since the program started. It waits for
    the GPU. More than 0: runs may differ in the last bits."""
    return sum(int(count) for count in _spilled.values())
