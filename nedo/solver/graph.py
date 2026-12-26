"""CUDA Graph capture for resident multi-step solver inference.

IterationGraph owns private GPU copies of State, Control, body contact planes, and fixed-capacity
contact pair buffers, and captures the full per-step lifecycle (body refit -> conditional prepare ->
while-loop of learned optimizer iterations with in-graph DAT refresh -> conditional finish).

When `reuse_contacts=True`, consecutive calls to `Solver.step` / `Solver.step_many` stay GPU-resident
without host synchronization until an energy query or contact buffer capacity overflow occurs.
"""
from dataclasses import replace
from weakref import proxy

import torch
import triton
import warp as wp

from ..collision import GridQuery, pack
from ..energy import StitchEnergy
from ..nn.fused import FusedOptimizer
from ..state import BodyContact, ContactPairs, ContactPlanes, ContactSnapshot, State
from ..warp_utils import from_torch, recording, stream_from_torch
from .balance import EACH, LAST, Balance
from .course import Course
from .flight import OPENING
from .guard import _DOWN, SOLVED
from .linear import Linear

# Status buffer layout shared between Python and captured Warp kernels.
ITER_INDEX = wp.constant(0)
_REFRESH = wp.constant(1)
_LIMIT = wp.constant(2)
_UPDATED = wp.constant(3)
_VT_COUNT = wp.constant(4)
_EE_COUNT = wp.constant(5)
_OVERFLOW = wp.constant(6)
_STATUS_SIZE = 7


@wp.kernel(enable_backward=False)
def _reset_step_status(status: wp.array[int], prepare_pending: wp.array[int], finish_flag: wp.array[int],
                       condition: wp.array[int], limit: int, do_finish: int, first_step: int):
    if first_step != 0:
        status[_OVERFLOW] = 0
    elif status[_REFRESH] != 0:
        status[_OVERFLOW] = 1
    if status[_OVERFLOW] == 0:
        status[ITER_INDEX] = 0
        status[_REFRESH] = 0
        status[_LIMIT] = limit
        status[_UPDATED] = 0
        prepare_pending[0] = 1
        finish_flag[0] = do_finish
    else:
        prepare_pending[0] = 0
        status[ITER_INDEX] = limit
        condition[0] = 0
        finish_flag[0] = 0


@wp.kernel(enable_backward=False)
def _maybe_finish(candidate: wp.array[wp.vec3], positions: wp.array[wp.vec3],
                  velocity: wp.array[wp.vec3], previous_velocity: wp.array[wp.vec3],
                  status: wp.array[int], finish_flag: wp.array[int], dt: float):
    if finish_flag[0] == 0 or status[ITER_INDEX] != status[_LIMIT] or status[_REFRESH] != 0:
        return
    i = wp.tid()
    previous_velocity[i] = velocity[i]
    velocity[i] = (candidate[i] - positions[i]) / dt
    positions[i] = candidate[i]


@wp.kernel
def _accept(previous: wp.array[wp.vec3], proposed: wp.array[wp.vec3], gradient: wp.array[wp.vec3],
            scale: wp.array[wp.vec3], positions: wp.array[wp.vec3], last_gradient: wp.array[wp.vec3],
            last_update: wp.array[wp.vec3], log_scale: wp.array[wp.vec3],
            status: wp.array[int], condition: wp.array[int], refresh: wp.array[int],
            wanted: wp.array[int], running: wp.array[int], max_log_scale: float,
            best: wp.array[wp.vec3], orders: wp.array[int], near: wp.array[int], beside: wp.array[int],
            pushed: wp.array[wp.vec3], asked: wp.array[wp.vec3], flags: wp.array[int], early: int):
    i = wp.tid()
    if orders[0] != 0:  # the guard keeps this point (guard.py)
        best[i] = previous[i]
    move = proposed[i] - previous[i]
    if pushed.shape[0] > 0 and wp.length_sq(pushed[i]) > 0.0:
        # The network remembers its own share of the move, not that of the whole object (balance.py).
        move -= wp.dot(move, asked[i]) / wp.max(wp.length_sq(asked[i]), 1.0e-30) * pushed[i]
    last_update[i] = move
    last_gradient[i] = gradient[i]
    positions[i] = proposed[i]
    if i < log_scale.shape[0]:
        s = scale[i]
        log_scale[i] = wp.vec3(
            wp.min(s[0], max_log_scale),
            wp.min(s[1], max_log_scale),
            wp.min(s[2], max_log_scale),
        )
    if i == 0:
        status[ITER_INDEX] += 1
        status[_REFRESH] = refresh[0]
        if flags.shape[0] > 0 and (wanted[0] != 0 or (early != 0 and orders[SOLVED] != 0 and status[ITER_INDEX] < status[_LIMIT])):
            flags[0] = 1  # not foreseen (course.py)
        if orders[SOLVED] != 0 and wanted[0] == 0 and refresh[0] == 0:
            status[ITER_INDEX] = status[_LIMIT]  # solved well enough: as if all iterations were done
        condition[0] = wp.int32(status[ITER_INDEX] < status[_LIMIT] and status[_REFRESH] == 0)
        running[0] = wp.int32(condition[0] != 0 and wanted[0] == 0)
        if near[0] != 0:  # with whole objects (balance.py), so in the other loop
            beside[0] = running[0]
            running[0] = 0


@wp.kernel
def _go_on(status: wp.array[int], condition: wp.array[int], running: wp.array[int]):
    """Whether the step goes on, once a second solve may have changed how many iterations it gets."""
    condition[0] = wp.int32(status[ITER_INDEX] < status[_LIMIT] and status[_REFRESH] == 0)
    running[0] = condition[0]


@wp.kernel
def _is_due(status: wp.array[int], near: wp.array[int], loose: wp.array[float], due: wp.array[int]):
    """Whether the time step got to its end, and ends with iterations that only move whole objects.
    loose: empty, or -1 if only held things ask (Balance.start)."""
    due[0] = wp.int32(near[0] != 0 and (loose.shape[0] == 0 or loose[0] >= 0.0) and status[_REFRESH] == 0 and status[ITER_INDEX] >= status[_LIMIT])


@wp.kernel
def _check_capacity(summary: wp.array[wp.int64], vertex_capacity: int, edge_capacity: int,
                    vertex_rows: int, edge_rows: int, vertex_unbounded: bool, edge_unbounded: bool,
                    safe: wp.array[int], status: wp.array[int], condition: wp.array[int],
                    running: wp.array[int]):
    running[0] = 1  # for the iterations after this refresh, if the outer loop goes on
    vt_total = summary[0]
    vt_max_row = summary[1]
    ee_total = summary[2]
    ee_max_row = summary[3]
    fits = vt_total <= wp.int64(vertex_capacity) and ee_total <= wp.int64(edge_capacity)
    fits = fits and (not vertex_unbounded or vt_max_row <= wp.int64(vertex_rows))
    fits = fits and (not edge_unbounded or ee_max_row <= wp.int64(edge_rows))
    safe[0] = wp.int32(fits)
    status[_REFRESH] = wp.int32(not fits)
    if not fits:
        condition[0] = 0
        return
    status[_UPDATED] = 1
    status[_VT_COUNT] = wp.int32(vt_total)
    status[_EE_COUNT] = wp.int32(ee_total)


@wp.kernel(enable_backward=False)
def _remap_surface_ids(ids: wp.array[wp.int32], surface_ids: wp.array[wp.int32], status: wp.array[int]):
    i = wp.tid()
    if i < status[_VT_COUNT]:
        ids[i] = surface_ids[ids[i]]


@wp.func_native("""
#if defined(__CUDA_ARCH__)
    for (int k = 0; k < 3; ++k) {
        float a = i < x.shape[0] ? fabsf(x.data[i][k]) : 0.0f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFFu, a, o));
        if ((i & 31) == 0) wp::atomic_max(largest, k, a);
    }
#else
    for (int k = 0; k < 3 && i < x.shape[0]; ++k) wp::atomic_max(largest, k, wp::abs(x.data[i][k]));
#endif
""")
def _largest_of(i: wp.int32, x: wp.array[wp.vec3], largest: wp.array[wp.float32]): ...


@wp.kernel(enable_backward=False, grid_stride=False)
def _largest(x: wp.array[wp.vec3], largest: wp.array[float]):
    """On each axis the largest coordinate. For whole groups of 32 threads."""
    _largest_of(wp.tid(), x, largest)


@wp.kernel(enable_backward=False)
def _open_scale(largest: wp.array[float], share: float, tiny: float, log_scale: wp.array[wp.vec3]):
    """Solver.open_log_scale in one launch."""
    for k in range(3):
        log_scale[0][k] = wp.max(log_scale[0][k], wp.log(wp.max(share * largest[k], tiny)))
        largest[k] = 0.0


@wp.kernel(enable_backward=False)
def _prepared(status: wp.array[int], condition: wp.array[int], pending: wp.array[int]):
    condition[0] = 1 - status[_REFRESH]
    pending[0] = 0


@wp.kernel(enable_backward=False)
def _predictor_init(refresh: wp.array[int], remaining: wp.array[int],
                    status: wp.array[int], cond: wp.array[int]):
    remaining[0] = OPENING - 1
    cond[0] = wp.int32(refresh[0] != 0 and status[_REFRESH] == 0)


@wp.kernel(enable_backward=False)
def _predictor_advance(refresh: wp.array[int], remaining: wp.array[int],
                       status: wp.array[int], cond: wp.array[int]):
    remaining[0] -= 1
    cond[0] = wp.int32(refresh[0] != 0 and remaining[0] > 0 and status[_REFRESH] == 0)


@wp.kernel(enable_backward=False)
def _predictor_again(remaining: wp.array[int], status: wp.array[int], cond: wp.array[int]):
    """All moves anew, from where the objects flew to."""
    remaining[0] = OPENING
    cond[0] = wp.int32(status[_REFRESH] == 0)


class IterationGraph:
    """Captured CUDA Graph executing solver iterations (and optional resident steps) on GPU."""

    def __init__(self, solver, state, control, *, body_stiffness, cloth_stiffness):
        # Release graph pools with the owning solver, not during a later capture's GC.
        self.solver = proxy(solver)
        self.body_stiffness = body_stiffness
        self.cloth_stiffness = cloth_stiffness
        self.key = (body_stiffness, cloth_stiffness)
        self.network = solver.inference_network()
        self.recorded_energy = solver.energy  # another one put in its place takes another graph
        self.resident = None
        self.loaded = {}  # which controls the last step had
        self.entered = False  # whether enter() took the state and no step has followed
        self.last_status = [0] * _STATUS_SIZE

        self._init_state(solver, state, control)
        self._init_contact_buffers(solver, state)
        self._capture_graph(state, control)

    def _init_state(self, solver, state, control):
        prev_vel = state.velocity if state.previous_velocity is None else state.previous_velocity
        self.state = State(
            state.positions.clone(),
            state.velocity.clone(),
            previous_velocity=prev_vel.clone(),
            history=state.history.clone(),
            candidate=state.candidate.clone(),
            inertial=state.inertial.clone(),
        )
        self.control = replace(
            control,
            body_current=control.body_current.clone(),
            body_next=control.body_next.clone(),
            pin_targets=None if control.pin_targets is None else control.pin_targets.clone(),
        )
        self.body: ContactPlanes | None = None
        if state.body_contact is not None:
            contact = state.body_contact
            self.body = contact.planes().clone() if isinstance(contact, BodyContact) else contact.clone()

        if isinstance(solver.energy, StitchEnergy):
            base_stitch = solver.energy
            self.energy = StitchEnergy(
                base_stitch.base,
                base_stitch.indices,
                base_stitch.ratios,
                base_stitch.stiffness,
                base_stitch.attachment_ids,
                base_stitch.attachment_stiffness,
            )
            targets = control.attachment_targets
            if targets is None:
                targets = base_stitch.targets
            self.energy.targets = None if targets is None else targets.clone()
        else:
            self.energy = solver.energy

    def _init_contact_buffers(self, solver, state):
        device = state.positions.device
        raw = state.collision_snapshot.contacts
        vt_reserve, ee_reserve = solver.config.graph_pair_reserve or (0, 0)
        headroom = 8 if getattr(solver.detector, "surface_ids", None) is not None else 4
        vt_cap = max(headroom * triton.next_power_of_2(max(len(raw.vertex_ids), 1)), 131072, vt_reserve)
        ee_cap = max(headroom * triton.next_power_of_2(max(len(raw.edge_a), 1)), 262144, ee_reserve)
        self.bucket_ends = torch.zeros(32, dtype=torch.int32, device=device)
        self.bucket_ends_wp = wp.from_torch(self.bucket_ends)
        self.pairs = ContactPairs(
            torch.empty(vt_cap, dtype=torch.int32, device=device),
            torch.empty(vt_cap, dtype=torch.int32, device=device),
            torch.empty(ee_cap, dtype=torch.int32, device=device),
            torch.empty(ee_cap, dtype=torch.int32, device=device),
            bucket_ends=self.bucket_ends,
            bucket_radius=float(solver.config.query_radius),
        )
        self.snapshot = ContactSnapshot(state.collision_snapshot.reference.clone(), self.pairs)
        self.snapshot_source = None

        self.status = torch.zeros(_STATUS_SIZE, dtype=torch.int32, device=device)
        self.pair_counts = self.status[_VT_COUNT:_EE_COUNT + 1]
        self.condition = torch.ones(1, dtype=torch.int32, device=device)
        self.no_refresh = torch.zeros_like(self.condition)
        self.wanted = torch.zeros_like(self.condition)  # new contact pairs, by the last iteration
        self.running = torch.ones_like(self.condition)  # more iterations with the pairs at hand
        self.safe = torch.ones_like(self.condition)
        self.prepare_pending = torch.zeros_like(self.condition)
        self.finish_flag = torch.zeros_like(self.condition)

        self.status_wp = wp.from_torch(self.status)
        self.condition_wp = wp.from_torch(self.condition)
        self.wanted_wp = wp.from_torch(self.wanted)
        self.running_wp = wp.from_torch(self.running)
        self.safe_wp = wp.from_torch(self.safe)
        self.none, self.no_flags = torch.zeros((0, 3), device=device), torch.zeros(0, dtype=torch.int32, device=device)
        self.largest = torch.zeros(3, device=device)
        self.near, self.due = torch.zeros_like(self.condition), torch.zeros_like(self.condition)
        self.near_wp, self.due_wp = wp.from_torch(self.near), wp.from_torch(self.due)
        self.beside = torch.zeros_like(self.condition)  # more of those with whole objects
        self.beside_wp = wp.from_torch(self.beside)
        self.prepare_pending_wp = wp.from_torch(self.prepare_pending)
        self.finish_flag_wp = wp.from_torch(self.finish_flag)

        if solver.config.initialization != "inertial" and solver.dat is not None:
            self.pred_remaining = torch.zeros_like(self.condition)
            self.pred_cond = torch.zeros_like(self.condition)
            # Without gravity both are the same.
            self.pred_target = torch.empty_like(state.positions) if solver.model.config.gravity != 0.0 else self.state.inertial
            self.flight = solver.take_flight()
            self.pred_remaining_wp = wp.from_torch(self.pred_remaining)
            self.pred_cond_wp = wp.from_torch(self.pred_cond)
        else:
            self.pred_target = None

        self.surface_ids = getattr(solver.detector, "surface_ids", None)
        self.surface_ids_wp = None if self.surface_ids is None else wp.from_torch(self.surface_ids)

        num_components = len(solver.body_query.components) if solver.body_query is not None else 1
        if num_components == 1:
            prev_face_shape = (len(state.positions),)
        else:
            prev_face_shape = (len(state.positions), num_components)
        self.body_prev_faces = torch.full(prev_face_shape, -1, dtype=torch.int32, device=device)

        source_query = solver.detector.captured_query if solver.dat is not None else None
        self.query_source = source_query
        if source_query is not None:
            self.query = GridQuery(
                solver.detector,
                source_query.positions,
                source_query.radius,
                source_query.epsilon,
                source_query.capacities,
                capture=False,
            )
        else:
            self.query = None
        self.balance = None if self.query is None else Balance.of(solver)
        self.linear = None if self.query is None else Linear(solver)
        self.course = Course.of(self, _LIMIT)
        self.no_cloth_contact = solver.dat is None and solver.model.config.cloth_contact_stiffness == 0.0
        self.prepare_in_graph = (self.query is not None and solver.config.reuse_contacts) or self.no_cloth_contact

    def _capture_graph(self, state, control):
        device = state.positions.device
        self.load(state, control)
        bodies = self.solver.bodies
        kept = None if bodies is None else bodies.save()
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        warp_stream = stream_from_torch(stream)
        with torch.cuda.stream(stream), wp.ScopedStream(warp_stream, sync_enter=False, sync_exit=False):
            self._warmup(state, control)
        torch.cuda.current_stream(device).wait_stream(stream)
        if bodies is not None:
            bodies.load(kept)
        # Private pool keeps temporary allocations valid across conditional captures.
        self.pool = torch.cuda.MemPool()
        self.graph = torch.cuda.CUDAGraph()
        with (recording(self, self.graph, stream=stream), torch.cuda.use_mem_pool(self.pool),
              wp.ScopedStream(warp_stream, sync_enter=False, sync_exit=False)):
            wp.capture_begin(stream=warp_stream, external=True)
            try:
                self._capture_body(warp_stream)
            finally:
                self.wp_graph = wp.capture_end(stream=warp_stream)
        self.snapshot_source = None

    def _launch_finish(self):
        state = self.state
        if self.solver.bodies is not None:
            self.solver.bodies.finish(self.solver.model.config.dt, self.status_wp, self.finish_flag_wp)
        wp.launch(
            _maybe_finish,
            len(state.positions),
            inputs=[
                from_torch(state.candidate, dtype=wp.vec3),
                from_torch(state.positions, dtype=wp.vec3),
                from_torch(state.velocity, dtype=wp.vec3),
                from_torch(state.previous_velocity, dtype=wp.vec3),
                self.status_wp,
                self.finish_flag_wp,
                float(self.solver.model.config.dt),
            ],
        )
        if self.balance is not None:
            held = from_torch(self.balance.held)
            self.balance.is_held(self.due_wp, self.status_wp, self.finish_flag_wp, held)
            wp.capture_if(held, lambda: self.balance.keep_speed(self.solver, state.candidate, state.velocity, state.previous_velocity,
                                                                self.body, self.pairs, self.pair_counts))

    def keep_speed(self, velocity, before):
        """The same after a step that the host ends (Solver.finish): the first of a run, one after overwrite(), and one whose
        contact pairs outgrew their room."""
        if self.balance is not None and int(self.due[0]) and float(self.balance.share[0]) < 1.0:
            self.balance.keep_speed(self.solver, self.state.candidate, velocity, before, self.body, self.pairs, self.pair_counts)

    def _warmup(self, state, control):
        if self.prepare_in_graph:
            self.prepare()
            if self.pred_target is not None:
                self._look_far()
                self._plan()
                self._fly()
                self._predictor_step()
        self.snapshot_source = None
        self.load(state, control)
        self.iteration()
        if self.balance is not None:
            self._start()
            self.iteration(True)
            self.whole_objects()
            self._launch_due()
        if self.linear is not None:
            counts = self.solver.guard.counts[_DOWN:]
            kept = counts.clone()  # this is no time step, and _after_second puts back what no _begin_second kept
            self.straight()
            if self.linear.again is not None:
                self._second_solve(self.gradient())
            counts.copy_(kept)
        if self.query is not None:
            self.refresh()
        if self.course is not None:
            self.course.fit()
        self.finish_flag.zero_()
        self._launch_finish()
        self.snapshot_source = None
        self.load(state, control)

    def _capture_body(self, warp_stream):
        if self.prepare_in_graph:
            # Where the obstacles are is up to load_controls(): Warp's BVH refit needs scratch storage outside CUDA conditional nodes.
            wp.capture_if(self.prepare_pending_wp, self.prepare, stream=warp_stream)
        if self.query is None:
            wp.capture_while(self.condition_wp, self.iteration, stream=warp_stream)
        else:
            if self.course is None:
                self.running.fill_(1)
            if self.linear is not None:
                due = self.linear.whether(self.solver, self.condition_wp, self.status_wp, ITER_INDEX, _LIMIT)
                if self.course is None:
                    wp.capture_if(due, self.straight, stream=warp_stream)
            if self.course is None:
                wp.capture_while(self.condition_wp, self._iterate_and_refresh, stream=warp_stream)
            else:
                self.course.record(due)
            if self.balance is not None:
                self._launch_due()
                wp.capture_if(self.due_wp, lambda: [self.whole_objects() for _ in range(LAST)], stream=warp_stream)
        self._launch_finish()

    def _iterate_and_refresh(self):
        # Asking after every iteration whether to refresh would cost as much as two kernels, and
        # few steps need it. So the inner loop runs until a refresh is wanted or the step is done.
        if self.balance is not None:
            self._start()
        wp.capture_while(self.running_wp, self.iteration)
        if self.balance is not None:
            wp.capture_while(self.beside_wp, self._with_whole_objects)
        wp.capture_if(self.wanted_wp, self.refresh)

    def _with_whole_objects(self):
        self.iteration(True)
        for _ in range(EACH - 1):
            wp.capture_if(self.beside_wp, self.iteration)

    def _start(self, flags=None):
        """Which iterations come next: whether objects that ask for it are near each other. flags: the course's, if it counts on that."""
        self.balance.start(self.solver, self.state.candidate, self.state.velocity, self.body, self.pairs, self.pair_counts,
                           self.near_wp, self.running_wp, self.beside_wp, self.no_flags if flags is None else flags)

    def _launch_due(self):
        wp.launch(_is_due, 1, inputs=[self.status_wp, self.near_wp, from_torch(self.balance.loose), self.due_wp])

    def whole_objects(self):
        """An iteration without the network that moves each free object as a whole (balance.py)."""
        state, solver = self.state, self.solver
        gradient = self.energy.gradient(
            state.candidate, state.inertial, state.positions, self.body, cloth_pairs=self.pairs,
            pair_counts=self.pair_counts, body_stiffness=self.body_stiffness, cloth_stiffness=self.cloth_stiffness,
            reference=self.snapshot.reference)
        self.balance.step(solver, state.candidate, state.positions, gradient, self.body, self.snapshot, self.pair_counts, self.wanted)
        wp.capture_if(self.wanted_wp, self.refresh)

    def gradient(self):
        state = self.state
        return self.energy.gradient(
            state.candidate,
            state.inertial,
            state.positions,
            self.body,
            cloth_pairs=self.pairs,
            pair_counts=self.pair_counts,
            body_stiffness=self.body_stiffness,
            cloth_stiffness=self.cloth_stiffness,
            reference=self.snapshot.reference,
        )

    def straight(self):
        """The straight step (linear.py) and the first iteration, which needs the gradient that says whether to keep it."""
        gradient = self._solve()
        self.iteration(gradient=gradient)
        if self.balance is not None or self.linear.again is not None:  # else the loop begins with it
            wp.capture_if(self.wanted_wp, self.refresh)
        if self.linear.again is not None:
            self._up_to_five()

    def _up_to_five(self):
        """Iterations 2 to 5 of a step that may get a second solve (linear.py, look), which comes before the 4th. Whole
        objects move beside every second one, as in the loops."""
        if self.balance is not None:
            self._start()
        for beside in (True, False):
            wp.capture_if(self.condition_wp, lambda: self._one(beside))
        wp.capture_if(self.condition_wp, self._fourth)
        wp.capture_if(self.condition_wp, self._one)

    def _fourth(self):
        state, gradient = self.state, self.gradient()
        again = self.linear.look(self.solver, state.positions, state.candidate, gradient, self.status_wp, _LIMIT)
        wp.capture_if(again, lambda: self._second_solve(gradient), lambda: self._one(True, gradient))

    def _second_solve(self, gradient):
        gradient = self._solve(gradient)
        self.linear.after_second(self.solver, self.status_wp, _LIMIT)
        self._launch_go_on()
        if self.balance is not None:
            self._start()
        wp.capture_if(self.condition_wp, lambda: self._one(True, gradient))

    def _one(self, beside=False, gradient=None):
        """One iteration by itself, and new contact pairs if it wants them. beside: with whole objects, if they are near."""
        if self.balance is None:
            self.iteration(gradient=gradient)
            wp.capture_if(self.wanted_wp, self.refresh)
            return
        # At most one of the two flags is up, and after the first iteration the second one is not.
        wp.capture_if(self.beside_wp, lambda: self.iteration(beside, gradient=gradient))
        wp.capture_if(self.running_wp, lambda: self.iteration(gradient=gradient))
        wp.capture_if(self.wanted_wp, lambda: [self.refresh(), self._start()])

    def _launch_go_on(self):
        wp.launch(_go_on, 1, inputs=[self.status_wp, self.condition_wp, self.running_wp])

    def _solve(self, gradient=None, course=None):
        """The linear solve, if it leads downhill. Returns the gradient where the step then is. course: takes note if new contact
        pairs are needed, which are then not looked for."""
        state, solver = self.state, self.solver
        gradient = self.gradient() if gradient is None else gradient
        move = self.linear.solve(solver, state.candidate, state.positions, gradient, self.body, self.pairs, self.pair_counts,
                                 body_stiffness=self.body_stiffness, cloth_stiffness=self.cloth_stiffness)
        alone = solver.bodies is None and solver.lines is None  # those look at where the points were once they have moved
        projection = solver.dat.project(self.snapshot, move, state.candidate, pair_counts=self.pair_counts, refresh_out=self.wanted,
                                        relative=True, positions_out=state.candidate if alone else None)
        if not alone:
            state.candidate.copy_(projection.positions)
        if course is not None:
            course.note(self.wanted_wp)
        else:
            wp.capture_if(self.wanted_wp, self.refresh)
        gradient = self.gradient()
        stale = self.linear.weigh(solver, state.candidate, gradient, self.status_wp, _LIMIT, self.wanted_wp)
        if course is None:  # it is only stale if there were new pairs
            wp.capture_if(wp.from_torch(stale), self.refresh)
        return gradient

    def mark_resident(self, state):
        self.resident = (state, state.frame)

    def enter(self, state):
        """Start from a state that has made no step yet: its contacts are found here, the rest is up to
        prepare() at the next replay. If they do not fit, no step is made and the next batch reports an
        overflow, so the host need not wait for the answer now. Returns whether this graph keeps states."""
        if not self.prepare_in_graph or self.query is None or self.query_source is not self.solver.detector.captured_query:
            return False
        self._fit_balance()
        mine, start = self.state, self.solver.network.initial_history(state.positions[None])
        torch._foreach_copy_(
            [mine.positions, mine.candidate, mine.velocity, mine.previous_velocity,
             mine.history.last_gradient, mine.history.last_update, mine.history.log_scale],
            [state.positions, state.positions, state.velocity, state.velocity,
             start.last_gradient, start.last_update, start.log_scale])
        if self.solver.body_query is not None:
            self.solver.body_query.invalidate_cache(self.body_prev_faces)
        stream = stream_from_torch(torch.cuda.current_stream(state.positions.device))
        with wp.ScopedStream(stream, sync_enter=False, sync_exit=False):
            self._find_contacts()
            self.pair_counts.mul_(self.safe)  # none of too many
            self.pack_snapshot()
        self.status[_OVERFLOW].zero_()
        if self.linear is not None:
            self.linear.pause.zero_()
        self.snapshot_source, self.entered = None, True
        self.mark_resident(state)
        return True

    def first_step(self, idx):
        """What _reset_step_status is told of step idx of a batch. After enter() the first one is not the
        first: it then looks at whether the contacts fitted."""
        entered, self.entered = self.entered, False
        return int(idx == 0 and not entered)

    def found(self):
        """The contact pairs it has now, for checks."""
        vt_count, ee_count = self.pair_counts.tolist()
        return ContactPairs(self.pairs.vertex_ids[:vt_count], self.pairs.face_ids[:vt_count],
                            self.pairs.edge_a[:ee_count], self.pairs.edge_b[:ee_count])

    def is_resident(self, state, key):
        return (
            self.prepare_in_graph
            and self.key == key
            and self.recorded_energy is self.solver.energy
            and self.resident is not None
            and self.resident[0] is state
            and self.resident[1] == state.frame
            and self.query_source is self.solver.detector.captured_query
        )

    def fits(self, snapshot):
        if self.query is not None and self.query_source is not self.solver.detector.captured_query:
            return False
        if self.recorded_energy is not self.solver.energy:
            return False
        return all(src.numel() <= dst.numel() for src, dst in zip(snapshot.contacts.tensors(), self.pairs.tensors()))

    def load_snapshot(self, snapshot):
        if snapshot is self.snapshot_source:
            return
        contacts = snapshot.contacts
        self.snapshot.reference.copy_(snapshot.reference)
        for dst, src in zip(self.pairs.tensors(), contacts.tensors()):
            dst[:len(src)].copy_(src)
        self.status[_VT_COUNT].fill_(len(contacts.vertex_ids))
        self.status[_EE_COUNT].fill_(len(contacts.edge_a))
        if contacts.bucket_ends is not None and contacts.bucket_radius == self.pairs.bucket_radius:
            self.bucket_ends.copy_(contacts.bucket_ends)
        else:
            self.bucket_ends[:16].fill_(len(contacts.vertex_ids))
            self.bucket_ends[16:].fill_(len(contacts.edge_a))
        self.snapshot_source = snapshot

    def load_controls(self, control):
        # What has not changed since the last step stays. The version counts what PyTorch wrote into a tensor.
        targets, sources, loaded = [], [], self.loaded
        for name in ("body_current", "body_next", "pin_targets"):
            source = getattr(control, name)
            if source is not None and not (name in loaded and loaded[name][0] is source and loaded[name][1] == source._version):
                targets.append(getattr(self.control, name))
                sources.append(source)
                loaded[name] = source, source._version
        if isinstance(self.energy, StitchEnergy) and self.energy.targets is not None:
            targets.append(self.energy.targets)
            attachment_targets = control.attachment_targets
            if attachment_targets is None:
                attachment_targets = self.solver.energy.targets
            sources.append(attachment_targets)
        if targets:
            torch._foreach_copy_(targets, sources)
        self.refit_body(control.body_next)

    def _fit_balance(self):
        if self.balance is not None and not self.balance.current:
            self.balance.fit(self.solver)
        if self.linear is not None and not self.linear.current:
            self.linear.fit(self.solver)

    def load(self, state, control):
        self.entered = False
        self._fit_balance()
        targets = [
            self.state.positions,
            self.state.velocity,
            self.state.previous_velocity,
            self.state.history.last_gradient,
            self.state.history.last_update,
            self.state.history.log_scale,
            self.state.candidate,
            self.state.inertial,
        ]
        prev_vel = state.velocity if state.previous_velocity is None else state.previous_velocity
        sources = [
            state.positions,
            state.velocity,
            prev_vel,
            state.history.last_gradient,
            state.history.last_update,
            state.history.log_scale,
            state.candidate,
            state.inertial,
        ]
        if self.body is not None:
            contact = state.body_contact
            targets.extend((self.body.collision_points, self.body.collision_displacement, self.body.collision_normals))
            sources.extend((contact.collision_points, contact.collision_displacement, contact.collision_normals))
            if self.solver.body_query is not None:
                self.solver.body_query.invalidate_cache(self.body_prev_faces)
            else:
                self.body_prev_faces.fill_(-1)
        torch._foreach_copy_(targets, sources)
        self.load_controls(control)
        self.status[ITER_INDEX].fill_(state.iteration)
        self.status[_UPDATED].zero_()
        if self.linear is not None and state.iteration == 0:
            self.linear.pause.zero_()  # another run: nothing of what this solver did before counts
        self.prepare_pending.zero_()
        self.finish_flag.zero_()
        self.load_snapshot(state.collision_snapshot)

    def refit_body(self, body):
        """The obstacles where they are at the end of this step, unless the query has them there already. Not recorded, as only the
        host knows that. body: what they were loaded from."""
        query = self.solver.body_query
        if query is None or not self.prepare_in_graph or (query.holds is not None and query.holds[0] is body and query.holds[1] == body._version):
            return
        stream = stream_from_torch(torch.cuda.current_stream(body.device))
        with wp.ScopedStream(stream, sync_enter=False, sync_exit=False):
            query.refit(self.control.body_next, merged=len(query.components) == 1)
        query.holds = body, body._version

    def prepare(self):
        state = self.state
        solver = self.solver
        control = self.control
        self._open_log_scale()
        if solver.prescribe_pins and solver.has_pins:
            state.positions[solver.pin_indices] = control.pin_targets
        self._find_obstacles(state.positions if solver.lines is None else solver.lines.ahead(solver.model.config, state))
        if solver.dat is None:
            solver.predict(state, control, inertial_out=state.inertial, target_out=state.candidate)
            self.status[_REFRESH:_REFRESH + 1].zero_()
            self.condition.fill_(1)
            self.prepare_pending.zero_()
            return
        self.status[_REFRESH:_REFRESH + 1].zero_()
        target = state.inertial if self.pred_target is None else self.pred_target
        solver.predict(state, control, inertial_out=state.inertial, target_out=target)
        if solver.bodies is not None:
            solver.bodies.begin(solver.model.config, [state.inertial] + ([] if target is state.inertial else [target]))
        projection = solver.dat.project(
            self.snapshot, target, state.positions, pair_counts=self.pair_counts, bodies=solver.bodies, lines=solver.lines,
            positions_out=state.candidate,
        )
        wp.capture_if(wp.from_torch(projection.needs_refresh), lambda: self._with_new_pairs(projection.needs_refresh))
        wp.launch(_prepared, 1, inputs=[self.status_wp, self.condition_wp, self.prepare_pending_wp])

    def _open_log_scale(self):
        """Solver.open_log_scale, the same bits in fewer launches."""
        positions, info = self.state.positions, torch.finfo(torch.float32)
        wp.launch(_largest, (len(positions) + 31) // 32 * 32, inputs=[from_torch(positions, dtype=wp.vec3), from_torch(self.largest)])
        wp.launch(_open_scale, 1, inputs=[from_torch(self.largest), 64 * info.eps, info.tiny,
                                          from_torch(self.state.history.log_scale.reshape(-1, 3), dtype=wp.vec3)])

    def _with_new_pairs(self, wanted):
        """What follows when the first move of a step got as far as the contact pairs reach."""
        self.refresh()
        if self.pred_target is not None:
            wp.launch(_predictor_init, 1, inputs=[wp.from_torch(wanted), self.pred_remaining_wp, self.status_wp, self.pred_cond_wp])
            wp.capture_if(self.pred_cond_wp, self._look_far)
            wp.capture_while(self.pred_cond_wp, self._predictor_step)

    def _find_obstacles(self, positions, moves=0):
        """The nearest point of each obstacle to every point, at least as far as that gets in so many moves."""
        solver, control = self.solver, self.control
        if solver.body_query is None:
            return
        solver.body_query.query_into(
            positions,
            control.body_next,
            control.body_current,
            self.body,
            max_dist=1.0e8,
            cull_radius=max(0.05, solver.model.config.body_contact_radius + solver.config.query_radius,
                            solver.model.config.body_contact_radius + moves * getattr(solver.dat, "radius", 0.0)),
            prev_faces=self.body_prev_faces,
            refit=False,
        )

    def _look_far(self):
        self.flight.look(self.state.positions, self.pred_target)
        wp.capture_if(self.flight.far_wp, self._plan)

    def _plan(self):
        self.flight.plan(self.state.positions, self.pred_target)
        wp.capture_if(self.flight.flies_wp, self._fly)

    def _fly(self):
        """Whole objects have far to go (flight.py)."""
        state = self.state
        self.flight.fly(state.positions, state.inertial, self.pred_target, state.candidate)
        self._find_obstacles(state.candidate, OPENING + self.solver.config.iterations)
        self.refresh()
        wp.launch(_predictor_again, 1, inputs=[self.pred_remaining_wp, self.status_wp, self.pred_cond_wp])

    def _predictor_step(self):
        if self.solver.bodies is not None:
            self.solver.bodies.go_on()
        projection = self.solver.dat.project(
            self.snapshot, self.pred_target, self.state.candidate, pair_counts=self.pair_counts,
            bodies=self.solver.bodies, lines=self.solver.lines,
        )
        self.state.candidate.copy_(projection.positions)
        wp.capture_if(wp.from_torch(projection.needs_refresh), self.refresh)
        wp.launch(
            _predictor_advance,
            1,
            inputs=[
                wp.from_torch(projection.needs_refresh),
                self.pred_remaining_wp,
                self.status_wp,
                self.pred_cond_wp,
            ],
        )

    def iteration(self, beside=False, gradient=None, flags=None, early=0):
        """beside: with a step of whole objects on top of the network's (balance.py). gradient: if it is known.
        flags: the course's, which learns if new pairs are wanted, and with `early` also if the step ends before its time."""
        state = self.state
        control = self.control
        solver = self.solver
        current = state.candidate
        if gradient is None:
            gradient = self.gradient()
        judged = isinstance(self.network, FusedOptimizer)
        update, history = self.network(
            gradient=gradient[None],
            history=state.history,
            pinned=solver.model.pinned,
            graph=solver.graph,
            most_cut=solver.most_cut,
            **(dict(guard=solver.guard, clock=self.status) if judged else {}),
        )
        # Without pins the limiter adds the update itself, or goes back to the guard's best point:
        # that saves a launch.
        relative = solver.dat is not None and not solver.has_pins
        if relative:
            if not judged:
                solver.guard.judge(self.network, state.history, history, solver.model.pinned, self.status)
            proposal = update[0]
            if solver.bodies is not None or solver.lines is not None or beside:
                proposal = proposal.clone()  # what the network remembers of its update stays without them
        else:
            proposal = solver.guard.propose(self.network, state.history, history, update[0], current,
                                            solver.model.pinned, self.status, judged=judged)
            proposal = solver.constrain(proposal, control)
        if beside:
            self.balance.beside(solver, current, state.positions, gradient, self.body, self.pairs, self.pair_counts,
                                update[0], proposal, relative)
        elif solver.bodies is not None:
            solver.bodies.solve(solver, current, state.positions, gradient, self.body, self.pairs, self.pair_counts,
                                proposal, relative=relative)
        if solver.lines is not None:
            solver.lines.solve(solver, current, state.positions, gradient, self.body, self.pairs, self.pair_counts, proposal,
                               relative=relative)
        refresh = self.no_refresh
        if solver.dat is not None:
            projection = solver.dat.project(
                self.snapshot, proposal, current, pair_counts=self.pair_counts, refresh_out=self.wanted,
                relative=relative, guard=solver.guard, bodies=solver.bodies, lines=solver.lines,
            )
            proposal = projection.positions
            refresh = projection.needs_refresh
        arrays = [
            from_torch(tensor.reshape(-1, 3), dtype=wp.vec3)
            for tensor in (
                current,
                proposal,
                history.last_gradient,
                history.log_scale,
                state.candidate,
                state.history.last_gradient,
                state.history.last_update,
                state.history.log_scale,
            )
        ]
        host_refresh = self.no_refresh if self.query is not None else refresh
        max_log_scale = 1.0e30 if solver.max_log_scale is None else solver.max_log_scale
        wp.launch(
            _accept,
            len(current),
            inputs=[*arrays, self.status_wp, self.condition_wp, wp.from_torch(host_refresh),
                    self.wanted_wp, self.running_wp, float(max_log_scale), solver.guard.best_wp,
                    solver.guard.orders_wp, self.near_wp, self.beside_wp,
                    from_torch(self.balance.move if beside else self.none, dtype=wp.vec3),
                    from_torch(self.balance.asked if beside else self.none, dtype=wp.vec3),
                    from_torch(self.no_flags if flags is None else flags), int(early)],
        )

    def refresh(self):
        self._find_contacts()
        wp.capture_if(self.safe_wp, self.pack_snapshot)

    def _find_contacts(self):
        if self.surface_ids is not None:
            torch.index_select(self.state.candidate, 0, self.surface_ids, out=self.query.positions)
        else:
            self.query.positions.copy_(self.state.candidate)
        self.query.calculate()
        wp.launch(
            _check_capacity,
            1,
            inputs=[
                wp.from_torch(self.query.summary),
                len(self.pairs.vertex_ids),
                len(self.pairs.edge_a),
                self.query.vt.capacity,
                self.query.ee.capacity,
                self.query.vt.limit is None,
                self.query.ee.limit is None,
                self.safe_wp,
                self.status_wp,
                self.condition_wp,
                self.running_wp,
            ],
        )

    def _pack_slot(self, slot, sources, targets):
        pack[(triton.cdiv(slot.counts.numel(), 4),)](
            slot.kept, slot.targets, slot.offsets, sources, targets,
            slot.counts.numel(), slot.capacity, 4, 32, not slot.is_vt, num_warps=4,
        )

    def pack_snapshot(self):
        self.snapshot.reference.copy_(self.state.candidate)
        if self.query.counting is not None:
            self.query.counting.copy_pairs_into(
                self.pairs, self.status_wp, self.surface_ids_wp, self.bucket_ends_wp,
            )
            return
        self._pack_slot(self.query.vt, self.pairs.vertex_ids, self.pairs.face_ids)
        if self.surface_ids_wp is not None:
            wp.launch(
                _remap_surface_ids,
                len(self.pairs.vertex_ids),
                inputs=[from_torch(self.pairs.vertex_ids), self.surface_ids_wp, self.status_wp],
            )
        self._pack_slot(self.query.ee, self.pairs.edge_a, self.pairs.edge_b)
        self.bucket_ends[:16].copy_(self.status[_VT_COUNT:_VT_COUNT + 1].expand(16))
        self.bucket_ends[16:].copy_(self.status[_EE_COUNT:_EE_COUNT + 1].expand(16))

    def _sync_detector_buffers(self):
        if self.query is not None and self.last_status[_UPDATED] and self.query.counting is None:
            self.solver.detector.buffers["vt"] = (self.query.vt.targets, self.query.vt.counts)
            self.solver.detector.buffers["ee"] = (self.query.ee.targets, self.query.ee.counts)

    def run(self, limit):
        """limit: of the iterations of this time step. The first solve can raise it: last_status[_LIMIT]."""
        self.status[_LIMIT].fill_(limit)
        self.condition.fill_(1)
        self.graph.replay()
        self.last_status = self.status.tolist()
        self._sync_detector_buffers()
        return self.last_status[ITER_INDEX], self.last_status[_REFRESH]

    def run_resident_batch(self, controls, *, do_finish_last):
        stream = stream_from_torch(torch.cuda.current_stream(self.state.positions.device))
        last_idx = len(controls) - 1
        for idx, control in enumerate(controls):
            self.load_controls(control)
            do_finish = int(do_finish_last) if idx == last_idx else 1
            with wp.ScopedStream(stream, sync_enter=False, sync_exit=False):
                wp.launch(
                    _reset_step_status,
                    1,
                    inputs=[
                        self.status_wp,
                        self.prepare_pending_wp,
                        self.finish_flag_wp,
                        self.condition_wp,
                        self.solver.config.iterations,
                        do_finish,
                        self.first_step(idx),
                    ],
                )
            self.graph.replay()
        self.last_status = self.status.tolist()
        self._sync_detector_buffers()
        return bool(self.last_status[_OVERFLOW] or self.last_status[_REFRESH])

    def active_pairs(self) -> ContactPairs:
        vt_count = self.last_status[_VT_COUNT]
        ee_count = self.last_status[_EE_COUNT]
        return ContactPairs(
            self.pairs.vertex_ids[:vt_count],
            self.pairs.face_ids[:vt_count],
            self.pairs.edge_a[:ee_count],
            self.pairs.edge_b[:ee_count],
        )

    def store_snapshot(self, state):
        if self.query is not None and self.last_status[_UPDATED] and not self.last_status[_REFRESH]:
            vt_count = self.last_status[_VT_COUNT]
            ee_count = self.last_status[_EE_COUNT]
            pairs = ContactPairs(
                self.pairs.vertex_ids[:vt_count].clone(),
                self.pairs.face_ids[:vt_count].clone(),
                self.pairs.edge_a[:ee_count].clone(),
                self.pairs.edge_b[:ee_count].clone(),
                bucket_ends=self.bucket_ends.clone(),
                bucket_radius=self.pairs.bucket_radius,
            )
            state.collision_snapshot = ContactSnapshot(self.snapshot.reference.clone(), pairs)
            self.snapshot_source = state.collision_snapshot

    def store(self, state, *, materialize_snapshot=True):
        state.candidate = self.state.candidate.clone()
        state.inertial = self.state.inertial.clone()
        state.body_contact = self.body
        state.history = self.state.history.clone()
        if materialize_snapshot:
            self.store_snapshot(state)
