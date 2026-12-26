"""The usual course of a time step, recorded without conditions.

A recorded graph can skip launches or repeat them, but asking costs: about 6 microseconds for a condition that does not
hold and 11 for one that does, as much as 5 to 10 small kernels. A step used to ask 20 to 35 times, mostly whether new
contact pairs are needed, and after the first look of a step they hardly ever are.

So the first six iterations and the solve before them are recorded as they nearly always go, one launch after the other.
If something else turns out to be needed on the way, the step goes back to a copy made at its start and takes the way with
all the questions (graph.py, straight): it does the same launches on the same numbers, so either way gives the same bits.
After that the next steps take the long way at once: 8 of them, twice as many each time it happens again, half as many
after a step that went well.

What it cannot foresee: new pairs after the solve or in the six iterations, objects that are near each other only for a
part of them, and in scenes with whole objects (balance.py) a step that ends early. Without whole objects and cloth, where
many steps end early, it asks before each iteration that may not be needed.
"""
from weakref import proxy

import torch
import warp as wp

from ..sums import counter_of_spills
from ..warp_utils import from_torch, warp_stream

wp.set_module_options({"enable_backward": False})

ITERATIONS = 6  # that are recorded in a row
USED = True  # tests turn this off
GO_BACK = False  # tests: go back at the end of every step, however it went
WORDS = 16  # of 4 bytes, that one thread copies
SMALL = 16384  # bytes. Of what the solver's parts keep, everything up to this size is in the copy
_SHORTEST, _LONGEST = wp.constant(8), wp.constant(256)

# What `flags` holds.
_MISSED = wp.constant(0)  # something was needed that the course does not have
_PAUSE = wp.constant(1)  # steps to leave it out
_LENGTH = wp.constant(2)  # how many it was the last time
_WENT = wp.constant(3)  # it was taken in this step, and nothing was missed


@wp.kernel
def _set_out(due: wp.array[int], flags: wp.array[int], go: wp.array[int], running: wp.array[int]):
    running[0] = 1
    flags[_MISSED] = 0
    flags[_WENT] = 0
    go[0] = wp.int32(due[0] != 0 and flags[_PAUSE] == 0)
    if due[0] != 0 and flags[_PAUSE] > 0:
        flags[_PAUSE] -= 1


@wp.kernel
def _note(wanted: wp.array[int], flags: wp.array[int]):
    if wanted[0] != 0:
        flags[_MISSED] = 1


@wp.kernel
def _arrive(wanted: wp.array[int], condition: wp.array[int], back: int, flags: wp.array[int]):
    """wanted: new pairs after the last iteration. If more iterations follow, those begin with them."""
    if back != 0 or (wanted[0] != 0 and condition[0] == 0):
        flags[_MISSED] = 1
    if flags[_MISSED] == 0:
        flags[_WENT] = 1
        flags[_LENGTH] /= 2
    elif back == 0:
        flags[_LENGTH] = wp.clamp(2 * flags[_LENGTH], _SHORTEST, _LONGEST)
        flags[_PAUSE] = flags[_LENGTH]


@wp.kernel
def _ask(condition: wp.array[int], due: wp.array[int], flags: wp.array[int], rest: wp.array[int], back: wp.array[int], begin: wp.array[int],
         on: wp.array[int]):
    """What is left of the step: anything at all, going back first, the solve, or more iterations after the course."""
    back[0] = flags[_MISSED]
    rest[0] = wp.int32(condition[0] != 0 or back[0] != 0)
    begin[0] = wp.int32(due[0] != 0 and flags[_WENT] == 0)
    on[0] = wp.int32(flags[_WENT] != 0 and condition[0] != 0)


@wp.func_native("""
    const int* a = (const int*)source.data[i];
    int* b = (int*)target.data[i];
    for (int k = 0; k < words.data[i]; ++k) b[k] = a[k];
""")
def _words(i: wp.int32, source: wp.array[wp.uint64], target: wp.array[wp.uint64], words: wp.array[wp.int32]): ...


@wp.kernel
def _copy(source: wp.array[wp.uint64], target: wp.array[wp.uint64], words: wp.array[wp.int32]):
    _words(wp.tid(), source, target, words)


class Course:
    """For one recorded graph."""

    @staticmethod
    def of(graph, limit):
        """None where a step does not begin like this."""
        if not USED or graph.linear is None or graph.solver.config.iterations < ITERATIONS:
            return None
        return Course(graph, limit)

    def __init__(self, graph, limit):
        """limit: where in the graph's status stands how many iterations the step gets."""
        self.graph, self.device, self.limit = proxy(graph), graph.status.device, limit
        ints = lambda n: torch.zeros(n, dtype=torch.int32, device=self.device)
        self.flags, self.keep = ints(4), None
        self.go, self.rest, self.back, self.begin, self.on = (ints(1) for _ in range(5))
        solver = graph.solver
        # Cloth never ends a step early (guard.py is asked about every point, and it always has some force left).
        self.ends = graph.balance is None and solver.guard.tolerance > 0 and not solver.model.has_cloth()

    def launch(self, kernel, count, inputs):
        with wp.ScopedStream(warp_stream(self.device), sync_enter=False, sync_exit=False):
            wp.launch(kernel, count, inputs=[from_torch(a) if isinstance(a, torch.Tensor) else a for a in inputs], device=str(self.device))

    # The copy

    def kept(self):
        """All that the course changes and a step on the long way reads: the points, the history, and whatever the parts
        of the solver remember. What is only worked out anew each time does no harm in it."""
        graph, solver = self.graph, self.graph.solver
        state, history = graph.state, graph.state.history
        large = [state.candidate, history.last_gradient, history.last_update, history.log_scale, solver.guard.best]
        if solver.bodies is not None:
            large += [solver.bodies.t[k] for k in solver.bodies.KEPT]
        parts = [vars(graph), *(vars(p) for p in (solver.guard, graph.linear, graph.balance, solver.bodies, solver.lines) if p is not None)]
        parts += [p["t"] for p in parts if isinstance(p.get("t"), dict)]
        parts += [p["touching"] for p in parts if isinstance(p.get("touching"), dict)]
        if solver.bodies is not None and solver.bodies.hung is not None:
            parts.append(vars(solver.bodies.hung))
        small = [counter_of_spills(self.device)]
        for part in parts:
            for value in part.values():
                small += [a for a in (value if isinstance(value, (list, tuple)) else (value,)) if isinstance(a, torch.Tensor)]
        small = [a for a in small if a.device == state.candidate.device and 0 < a.numel() * a.element_size() <= SMALL]
        mine, out = {a.data_ptr() for a in (self.flags, self.go)}, {}
        for a in large + small:
            size = a.numel() * a.element_size()
            if a.data_ptr() not in mine and a.is_contiguous() and size % 4 == 0 and a.data_ptr() % 4 == 0:
                out[a.data_ptr()] = max(size, out.get(a.data_ptr(), 0))
        missing = [a for a in large if a.numel() and a.data_ptr() not in out]
        if missing:
            raise RuntimeError("A course cannot keep an array with gaps")
        return out

    def fit(self):
        """Before the recording, once all parts have their arrays."""
        sizes = self.kept()
        self.keep = torch.zeros(sum(sizes.values()) // 4, dtype=torch.int32, device=self.device)
        there, here, words, at = [], [], [], self.keep.data_ptr()
        for address, size in sizes.items():
            for first in range(0, size, 4 * WORDS):
                there.append(address + first)
                here.append(at + first)
                words.append(min(4 * WORDS, size - first) // 4)
            at += size
        array = lambda a, kind: wp.array(a, dtype=kind, device=str(self.device))
        self.there, self.here, self.words = array(there, wp.uint64), array(here, wp.uint64), array(words, wp.int32)

        # So that nothing is compiled during the recording.
        none = from_torch(torch.zeros(1, dtype=torch.int32, device=self.device))
        self.launch(_set_out, 1, [none, self.flags, self.go, none])
        none = from_torch(torch.zeros(1, dtype=torch.int32, device=self.device))
        self.note(none)
        self.launch(_arrive, 1, [none, none, 0, self.flags])
        self.launch(_ask, 1, [none, none, self.flags, self.rest, self.back, self.begin, self.on])
        self.save()
        self.load()
        self.flags.zero_()

    def save(self):
        self.launch(_copy, len(self.words), [self.there, self.here, self.words])

    def load(self):
        self.launch(_copy, len(self.words), [self.here, self.there, self.words])

    # The step

    def record(self, due):
        """due: whether the step begins with a solve."""
        graph = self.graph
        self.launch(_set_out, 1, [due, self.flags, self.go, self.graph.running_wp])
        wp.capture_if(from_torch(self.go), self.run)
        self.launch(_ask, 1, [graph.condition_wp, due, self.flags, self.rest, self.back, self.begin, self.on])
        wp.capture_if(from_torch(self.rest), self.finish)

    def finish(self):
        """The long way, or the iterations after the course."""
        graph = self.graph
        wp.capture_if(from_torch(self.back), self.load)
        wp.capture_if(from_torch(self.begin), graph.straight)
        if graph.balance is not None:  # the 6th had whole objects beside it, so the next has none
            wp.capture_if(from_torch(self.on), self.seventh)
        wp.capture_while(graph.condition_wp, graph._iterate_and_refresh)

    def seventh(self):
        graph = self.graph
        graph.iteration()
        wp.capture_while(graph.beside_wp, graph._with_whole_objects)
        wp.capture_if(graph.wanted_wp, graph.refresh)

    def solve(self, gradient=None):
        return self.graph._solve(gradient, course=self)

    def note(self, wanted):
        self.launch(_note, 1, [wanted, self.flags])

    def look(self):
        """The gradient for the 4th iteration, after a second solve if the step needs one."""
        graph, linear = self.graph, self.graph.linear
        gradient = graph.gradient()
        if linear.again is None:
            return gradient

        def second():
            other = self.solve(gradient)
            linear.after_second(graph.solver, graph.status_wp, self.limit)
            graph._launch_go_on()
            if graph.balance is not None:
                graph._start(self.flags)
            if other is not gradient:
                gradient.copy_(other)

        wp.capture_if(linear.look(graph.solver, graph.state.positions, graph.state.candidate, gradient, graph.status_wp, self.limit), second)
        return gradient

    def run(self):
        graph, whole = self.graph, self.graph.balance is not None
        self.save()
        step = lambda beside=False, gradient=None, early=1: graph.iteration(beside, gradient=gradient, flags=self.flags, early=early)
        gradient = self.solve()
        step(gradient=gradient)
        if self.ends:
            step(early=0)
            wp.capture_if(graph.condition_wp, lambda: step(early=0))
            wp.capture_if(graph.condition_wp, lambda: step(gradient=self.look(), early=0))
            wp.capture_while(graph.running_wp, graph.iteration)
        else:
            if whole:
                graph._start(self.flags)
            step(whole)
            step()
            step(whole, self.look())
            step()
            if whole and graph.linear.again is not None:
                graph._start(self.flags)
            step(whole)
        self.launch(_arrive, 1, [graph.wanted_wp, graph.condition_wp, int(GO_BACK), self.flags])
