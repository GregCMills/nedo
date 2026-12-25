"""Goes back to the best point of a time step when the learned step size runs away.

The network multiplies its step size by up to e in every iteration, and nothing tells it that the
forces grow. After a hard landing of a soft solid it can go from 40 micrometres to its limit of
2.5 mm in six iterations. Cells turn inside out on the way, and the rest of the step does not
recover: the object gains energy from nowhere.

A line search in every iteration would prevent that, but NeDO converges less far with one (section
5 of its paper): a harmless rise of the force for an iteration or two belongs to its way down. So
this is a watchdog: the network does as it likes, and the point with the smallest force so far is
kept. When the force is more than LIMIT times that, and large in itself, the next move goes back
there, through the contact limiter like any other, and the solver goes on with a quarter of the step
size it had there. Steps in which this does not happen keep every bit.

It also says when a time step is solved: when no free point is left with a force of more than `tolerance`
times its weight. The force left over divided by a point's mass, times the time step squared, is how far it
would still move the point if nothing else held it. So it bounds the error that is left, and in weights it
means the same at every size, mesh and time step. The largest and not the average, so that a small thing
that is hit counts in a scene where much else rests. rigid.py asks the same of each hard body.
"""
import math

import torch
import warp as wp

from ..sums import sum_by
from ..warp_utils import from_torch, warp_stream

wp.set_module_options({"enable_backward": False})

LIMIT = 20.0
# Near rest the smallest force is next to nothing, and a step without history opens too far: both reach
# 20 times the smallest force and settle, but stayed below 75 weights in ten scenes. A runaway is
# at 760 weights by its third iteration.
FLOOR = 100.0  # weights
_SHRINK = wp.constant(math.log(0.25))
_GRAVITY = 9.81

# What `sizes` holds: root mean square forces per free vertex, N.
_FIRST = wp.constant(0)  # at the start of the step
_BEST = wp.constant(1)  # the smallest so far. Below 0: none yet
_FLOOR = wp.constant(2)  # FLOOR times the weight: a smaller force is no reason to go back
# What `orders` and `counts` hold.
_KEEP = wp.constant(0)  # the current point is the best so far
_BACK = wp.constant(1)  # go back
_ACTED = wp.constant(2)  # it went back in this time step
SOLVED = wp.constant(3)  # the current point is good enough, so the time step ends with this move
_STEPS = wp.constant(0)  # time steps in which it went back
_UNSOLVED = wp.constant(1)  # of those, the ones that ended by going back
_SPENT = 2  # iterations of the fused network
_DOWN = 3  # straight steps turned down (linear.py)
_HARD = 4  # time steps that got more iterations for a hard landing (linear.py)
_OUT = 5  # time steps without one, as those before were turned down
_PUSHED = 6  # time steps that got more iterations as a rigid body was pushed
SECOND = 7  # time steps with a second solve (linear.py), and after it how many of those solves were turned down


@wp.kernel
def _judge(stat: wp.array[float], parts: int, stride: int, clock: wp.array[int], limit: float,
           before: wp.array[wp.vec3], scale: wp.array[wp.vec3], sizes: wp.array[float],
           best_scale: wp.array[wp.vec3], orders: wp.array[int], counts: wp.array[int]):
    """clock: iterations done in this step, and at [2] how many it gets. before, scale: the log step
    size that led here and the one the network wants next."""
    total, free = float(0.0), float(0.0)
    for part in range(parts):
        peak = stat[part]
        total += stat[stride + part] * peak * peak
        free += stat[2 * stride + part]
    size = wp.sqrt(total / wp.max(free, 1.0))
    if clock[0] == 0 or sizes[_BEST] < 0.0:
        sizes[_FIRST] = size
        sizes[_BEST] = size
        best_scale[0] = before[0]
        orders[_KEEP] = 1
        orders[_BACK] = 0
        orders[_ACTED] = 0
        return
    last = clock[0] + 1 >= clock[2]
    allowed = limit
    if last:
        allowed = 0.5 * limit  # nothing after this can put it right
    # Written so that a force that is not a number goes back too.
    fine = size <= allowed * sizes[_BEST] or size <= wp.max(sizes[_FIRST], sizes[_FLOOR])
    orders[_KEEP] = wp.int32(fine and size < sizes[_BEST])
    orders[_BACK] = wp.int32(not fine)
    if fine:
        if size < sizes[_BEST]:
            sizes[_BEST] = size
            best_scale[0] = before[0]
        return
    best_scale[0] = best_scale[0] + wp.vec3(_SHRINK, _SHRINK, _SHRINK)
    scale[0] = best_scale[0]
    if orders[_ACTED] == 0:
        counts[_STEPS] += 1
        orders[_ACTED] = 1
    if last:
        counts[_UNSOLVED] += 1


@wp.kernel
def _propose(current: wp.array[wp.vec3], update: wp.array[wp.vec3], best: wp.array[wp.vec3],
             orders: wp.array[int], proposal: wp.array[wp.vec3]):
    i = wp.tid()
    if orders[_KEEP] != 0:
        best[i] = current[i]
    if orders[_BACK] != 0:
        proposal[i] = best[i]
    else:
        proposal[i] = current[i] + update[i]


_counts = {}  # one pair of counters per device, for all solvers since the program started


def went_back():
    """(time steps in which a solver went back to its best point, how many of them ended by it),
    since the program started. It waits for the GPU."""
    totals = [counts[:2].tolist() for counts in _counts.values()]
    return tuple(map(sum, zip(*totals))) if totals else (0, 0)


def turned_down():
    """Time steps whose straight step (linear.py) would have made the energy rise, except in hard landings, since the program started."""
    return sum(int(counts[_DOWN]) for counts in _counts.values())


def hard_landings():
    """Time steps that got more iterations for a hard landing (linear.py), since the program started."""
    return sum(int(counts[_HARD]) for counts in _counts.values())


def pushed():
    """Time steps that got more iterations only because a rigid body was pushed (linear.py), since the program started."""
    return sum(int(counts[_PUSHED]) for counts in _counts.values())


def left_out():
    """Time steps without a straight step, as the ones before had been turned down (linear.py), since the program started."""
    return sum(int(counts[_OUT]) for counts in _counts.values())


def second_solves():
    """(time steps with a second solve, how many of those solves were turned down), since the program started (linear.py)."""
    totals = [counts[SECOND:SECOND + 2].tolist() for counts in _counts.values()]
    return tuple(map(sum, zip(*totals))) if totals else (0, 0)


def spent():
    """Iterations of recorded solvers since the program started. It waits for the GPU."""
    return sum(int(counts[_SPENT]) for counts in _counts.values())


class Guard:
    """The buffers for one solver. Captured graphs hold their addresses."""

    def __init__(self, model, tolerance=0.0, gravity=_GRAVITY):
        wp.init()
        device = model.rest.device
        # Weights are at 9.81 m/s^2. Under weaker gravity motion is gentler and the tolerance shrinks with it, down to a tenth.
        share = min(1.0, max(0.1, abs(float(gravity)) / _GRAVITY))
        self.device, self.tolerance = device, float(tolerance) * share
        self.best = model.rest.new_zeros((len(model.rest), 3))
        self.best_scale = model.rest.new_zeros((1, 3))
        self.sizes = model.rest.new_zeros(3)
        self.orders = torch.zeros(4, dtype=torch.int32, device=device)
        self.best_wp, self.orders_wp = from_torch(self.best, dtype=wp.vec3), from_torch(self.orders)
        if device not in _counts:
            _counts[device] = torch.zeros(SECOND + 2, dtype=torch.int32, device=device)
        self.counts = _counts[device]
        self.light = model.rest.new_zeros(len(model.rest))  # one over the weight of each free point
        self.refit(model)

    def refit(self, model):
        """Start afresh, on the masses of this model. Nothing here waits for the GPU, and pinned
        vertices at the end change no bit."""
        weight = _GRAVITY * model.vertex_mass.reshape(-1) * ~model.pinned
        self.light.copy_(torch.where(weight > 0, 1.0 / torch.where(weight > 0, weight, 1.0), 0.0))
        weight = FLOOR * _GRAVITY * model.vertex_mass.reshape(-1) * ~model.pinned
        peak = weight.amax()
        shares = (weight / torch.where(peak > 0, peak, 1.0)).square()
        total = sum_by(1, torch.zeros(len(shares), dtype=torch.long, device=self.device), shares)
        self.sizes[_FIRST].zero_()
        self.sizes[_BEST].fill_(-1.0)
        self.sizes[_FLOOR].copy_(peak * (total[0] / (~model.pinned).sum().clamp_min(1)).sqrt())

    def forces(self, network, gradient, pinned):
        """Peak, sum of squares over peak squared and number of free vertices, in parts."""
        stat = getattr(network, "stat", None)
        if stat is not None:  # the fused network has just worked them out
            return stat, network.parts, network.parts_padded
        free = ~pinned
        size = gradient.reshape(-1, 3) * free[:, None]
        peak = size.abs().amax()
        shares = size / torch.where(peak > 0, peak, 1.0)
        return torch.stack((peak, shares.square().sum(), free.sum().to(peak.dtype))), 1, 1

    def buffers(self, clock):
        """What the fused network needs to judge by itself, in one of its kernels."""
        return self.sizes, self.best_scale, self.orders, self.counts, clock, LIMIT, self.tolerance

    def judge(self, network, history, updated, pinned, clock):
        """For networks that cannot do it themselves, and the plain loop.

        Decide whether the current point is the best so far or the next move goes back there, and in
        that case correct the step size in `updated`, the network's new history. Either `propose`
        carries it out, or the limiter and the end of the iteration do."""
        stat, parts, stride = self.forces(network, updated.last_gradient, pinned)
        vectors = lambda tensor: from_torch(tensor.reshape(-1, 3), dtype=wp.vec3)
        with wp.ScopedStream(warp_stream(self.device), sync_enter=False, sync_exit=False):
            wp.launch(_judge, 1, device=str(self.device), inputs=[
                from_torch(stat), parts, stride, from_torch(clock), LIMIT, vectors(history.log_scale),
                vectors(updated.log_scale), from_torch(self.sizes), vectors(self.best_scale), self.orders_wp,
                from_torch(self.counts)])

    def propose(self, network, history, updated, update, current, pinned, clock, *, judged=False):
        """Where to go from `current`: along `update`, or back. judged: the network has decided."""
        if not judged:
            self.judge(network, history, updated, pinned, clock)
        proposal = torch.empty_like(current)
        with wp.ScopedStream(warp_stream(self.device), sync_enter=False, sync_exit=False):
            wp.launch(_propose, len(current), device=str(self.device), inputs=[
                from_torch(current, dtype=wp.vec3), from_torch(update, dtype=wp.vec3), self.best_wp,
                self.orders_wp, from_torch(proposal, dtype=wp.vec3)])
        return proposal
