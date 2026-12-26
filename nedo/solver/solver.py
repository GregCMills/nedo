from dataclasses import dataclass, replace
import math

import torch
import warp as wp

from ..collision import BodyContactQuery, DAT, Detector, SurfaceDetector
from ..config import SolverConfig
from ..energy import Energy, StitchEnergy, TetEnergy, scalar_terms
from ..nn.fused import FusedOptimizer
from ..nn.network import MOST_CUT, MeshGraph
from ..state import ContactPairs, ContactSnapshot, Control, History, State
from ..warp_utils import KernelLauncher, warp_stream
from .balance import ROUNDS, Balance, may_be_stiff
from .flight import OPENING, Flight, pieces
from .guard import Guard
from .loss import Loss

_INIT_MODES = {"inertial": 0, "adaptive": 1, "gravity": 2}


@wp.kernel(enable_backward=False)
def _predict_step(
    positions: wp.array[wp.vec3],
    velocity: wp.array[wp.vec3],
    previous_velocity: wp.array[wp.vec3],
    vel_scale: float,
    dt: float,
    gravity_step: float,
    mode: int,
    inertial: wp.array[wp.vec3],
    target: wp.array[wp.vec3],
):
    i = wp.tid()
    v = velocity[i]
    inert = positions[i] + vel_scale * v
    inertial[i] = inert
    if mode == 0 or gravity_step == 0.0:
        target[i] = inert
    elif mode == 2:
        target[i] = wp.vec3(inert[0], inert[1] - gravity_step, inert[2])
    else:
        dy = wp.clamp((previous_velocity[i][1] - v[1]) * dt, 0.0, gravity_step)
        target[i] = wp.vec3(inert[0], inert[1] - dy, inert[2])


@dataclass(frozen=True)
class StepResult:
    positions: torch.Tensor
    history: History
    energy: torch.Tensor | None
    terms: dict[str, torch.Tensor] | None = None


class Solver:
    """Time-stepper optimizing the incremental potential with a learned graph optimizer."""

    def __init__(self, model, network, body_faces, *, config=None, prescribe_pins=False,
                 body_query=None, detector=None, graph=None, pin_indices=None, room=None):
        """room: a room.Room makes the arrays that long, for load(). `model` is then given without room,
        while states have room.vertices vertices and controls a pin target for each of `pin_indices`,
        of which those past the mesh's own do not matter but must be finite."""
        self.room = room
        self.bodies = None  # rigid ones that move by themselves (rigid.py). Set it before the first step
        self.lines = None  # ropes and threads (lines.py), likewise
        if room is not None:
            from .room import RoomyDetector, pad, pin_indices as with_spare

            bare, model = model, pad(model, room)
            detector = RoomyDetector(bare, model, room, config or SolverConfig())
            self.used = len(bare.rest)  # vertices of the mesh. Behind them there is only spare room
            pin_indices = with_spare(model, room)
        self.model = model
        self.network = network
        self.pin_indices = model.pinned.nonzero().flatten() if pin_indices is None else pin_indices
        self.has_pins = self.pin_indices.numel() > 0
        self.prescribe_pins = prescribe_pins
        self.config = config or SolverConfig()
        self._fused_cache = None
        self.iteration_graph = None
        self._launcher = KernelLauncher()
        volumetric = model.tets is not None
        base_energy = Energy(model, self.config)
        self.base_energy = base_energy
        self.energy = TetEnergy(base_energy) if volumetric else base_energy
        self.built_in = self.energy  # as it is before others are put around it
        if room is not None:
            self.detector = detector
        elif detector is not None:
            detector.model = model
            detector.config = self.config
            self.detector = detector
        else:
            self.detector = SurfaceDetector(model, self.config) if volumetric else Detector(model, self.config)
        if body_query is not None:
            self.body_query = body_query
        else:
            self.body_query = BodyContactQuery(body_faces) if len(body_faces) else None
        if self.body_query is not None:
            base_energy.set_obstacles(self.body_query.components)
        self.set_friction = base_energy.set_friction
        self.guard = Guard(model, self.config.tolerance, model.config.gravity)
        # Only cloth needs the limit on the step scale (nn/network.py, tied_scale).
        self.most_cut = (MOST_CUT * model.has_cloth())[None].to(model.rest.dtype)
        # m/s at which objects are to be taken as moving against each other whatever is near them. Below 0: what is near counts.
        self.called = torch.full((1,), -1.0, device=model.rest.device) if self.config.whole_on_call else None
        self.flight = None
        self.free = None  # what free_objects found in a mesh just loaded, for the graph
        self._empty_pairs = ContactPairs(
            *(torch.empty(0, dtype=torch.int32, device=model.rest.device) for _ in range(4))
        )

        if room is not None:
            self.graph = None  # the network has it as a table, which load() replaces
        elif graph is not None:
            self.graph = graph
        else:
            loops = torch.arange(len(model.rest), device=model.rest.device).expand(2, -1)
            graph_edges = model.edges if model.graph_edges is None else model.graph_edges
            edges = torch.cat((graph_edges.T, graph_edges.T.flip(0), loops), dim=1)
            self.graph = MeshGraph.build(edges, len(model.rest))

        if not network.training:
            self.inference_network()
        self.loss = None if model.tet_viscosity is None else Loss(self, self.config.loss_sweeps)
        if self.config.dat:
            self.dat = DAT(model, query_radius=self.config.query_radius, gamma=self.config.dat_gamma)
            # Cap learned log_scale to DAT's single-step displacement radius to prevent runaway scale feedback.
            self.max_log_scale = math.log(0.5 * self.dat.gamma * self.dat.query_radius)
        else:
            self.dat = None
            self.max_log_scale = None

    def _links(self):
        """What the network passes along between vertices, for a solver with room: every pair in a cell or an
        edge, and each vertex to itself."""
        model = self.model
        loops = torch.arange(self.used, device=model.rest.device).expand(2, -1)
        corners = model.tets.unbind(1)  # not model.tets[:, [i, j]]: a list as index is an upload that waits
        ends = [(corners[i], corners[j]) for i in range(4) for j in range(i + 1, 4)] + [model.edges.unbind(1)]
        pairs = torch.stack([torch.cat(side) for side in zip(*ends)])
        return torch.cat((pairs, pairs.flip(0), loops), 1)

    @torch.no_grad()
    def load(self, model):
        """Go on with another mesh, given without room, in the same arrays and with the same captured
        graph. Go on from a new State. Energies put around the built-in ones are the caller's to bring up
        to date (room.take_over). Raises OutOfRoom when something does not fit, here or in fitted(), which
        must follow: replace the solver then."""
        from .room import OutOfRoom, pad, pin_indices, take_over

        padded, self.used = pad(model, self.room), len(model.rest)
        for name, array in vars(self.model).items():
            other = getattr(padded, name)
            if not isinstance(array, torch.Tensor):
                continue
            if other is None or array.shape != other.shape:
                raise OutOfRoom(name)
            array.copy_(other)
        self.pin_indices.copy_(pin_indices(self.model, self.room))
        built_in = self.built_in
        built_in.base.load(self.model)
        if not take_over(built_in, TetEnergy(built_in.base), built_in.base):
            raise OutOfRoom("cells")
        if self.dat is not None:
            self.dat.load(self.model)
        self.detector.load(model)
        if self.loss is not None:
            self.loss.fit(self)
        self.guard.refit(self.model)
        self.most_cut.copy_(MOST_CUT * self.model.has_cloth())
        network = self.inference_network()
        piece, apart = pieces(self.model, ROUNDS)
        if self.flight is not None:
            self.flight.fit(piece, apart)
        # What only the GPU knows is asked for once, in fitted(): every answer makes the host wait.
        self._asked = torch.stack((network.load(*self._links(), self.used), self.model.pinned.sum(), 1 - self.detector.fits[0].long(),
                                   may_be_stiff(self.model, piece, apart).long()))
        if self.iteration_graph is not None:
            self.iteration_graph.resident = self.iteration_graph.snapshot_source = None
            if self.iteration_graph.balance is not None:
                self.iteration_graph.balance.current = False
            if self.iteration_graph.linear is not None:
                self.iteration_graph.linear.current = False

    def fitted(self):
        """Wait for the last load() and raise OutOfRoom if its mesh did not fit. Call it as late as you can,
        while the GPU works."""
        from .room import OutOfRoom

        graph = self.iteration_graph
        linear = None if graph is None else graph.linear
        if linear is not None and not linear.current:
            linear.fit(self)
        asked = self._asked if linear is None else torch.cat((self._asked, linear.count[None].to(self._asked.dtype)))
        degree, pins, close, stiff, *blocks = asked.tolist()
        for full, name in ((degree > self.room.degree, "neighbours"), (pins > self.room.pins, "pins"),
                           (close, "pairs too close to collide"), (blocks and blocks[0] > linear.most, "the matrix")):
            if full:
                raise OutOfRoom(name)
        if graph is not None and graph.query is not None and (stiff or graph.balance is not None):
            if Balance.lacks(graph.balance, self):
                raise OutOfRoom("whole objects")

    @torch.no_grad()
    def enter(self, state):
        """Take a new state into the captured graph, which then does all of its first step. prepare() does
        the same on the host, and waits for the GPU about ten times. Returns whether it could: without a
        graph that keeps states step() takes the state as usual."""
        graph = self.iteration_graph
        return graph is not None and graph.key == (None, None) and graph.enter(state)

    def clamp_log_scale(self, log_scale: torch.Tensor) -> torch.Tensor:
        return log_scale if self.max_log_scale is None else log_scale.clamp_max(self.max_log_scale)

    def open_log_scale(self, positions: torch.Tensor, log_scale: torch.Tensor) -> torch.Tensor:
        """The step scale a time step starts with: on each axis at least 64 times what float32 can
        resolve at the largest coordinate.

        The scale carries over from the last time step, where it went on shrinking after convergence.
        Below the resolution updates round to nothing. The network then sees that nothing changed and
        leaves the scale there. The factor lets vertices with a small share of the force move too."""
        finfo = torch.finfo(positions.dtype)
        smallest = 64 * finfo.eps * positions.abs().amax(-2)
        return torch.maximum(log_scale, smallest.clamp_min(finfo.tiny).log())

    @torch.no_grad()
    def detect(self, reference) -> ContactSnapshot:
        reference = reference.detach().contiguous().clone()
        contacts = self.detector.detect(
            reference,
            self.config.query_radius,
            capture=self.config.cuda_graph and not self.network.training,
        )
        return ContactSnapshot(reference, contacts)

    def constrain(self, positions, control):
        if not self.has_pins:
            return positions
        result = positions.clone()
        result[self.pin_indices] = control.pin_targets
        return result

    def _truncate(self, state, proposed):
        if self.dat is None:
            return proposed
        current = state.positions if state.candidate is None else state.candidate
        projection = self.dat.project(state.collision_snapshot, proposed, current, bodies=self.bodies, lines=self.lines)
        projected = projection.positions
        if projection.needs_refresh[0]:
            state.collision_snapshot = self.detect(projected)
        return projected

    def inference_network(self):
        if not FusedOptimizer.supports(self.network):
            if self.room is not None:
                raise ValueError("A solver with room needs the fused network: width 96 and depth 1")
            return self.network
        version = (id(self.network), tuple(p._version for p in self.network.parameters()))
        if self._fused_cache is None or self._fused_cache[0] != version:
            size = len(self.model.rest)
            if self.room is None:
                fused = FusedOptimizer(self.network, self.graph, size)
            else:
                fused = FusedOptimizer(self.network, None, size, self.room.degree, divided=self.room.divided)
                if int(fused.load(*self._links(), self.used)) > self.room.degree:
                    raise ValueError(f"A vertex has more than Room.degree={self.room.degree} neighbours")
            self._fused_cache = (version, fused)
            self.iteration_graph = None
        return self._fused_cache[1]

    def predict(self, state: State, control: Control, *, inertial_out=None, target_out=None):
        dt = self.model.config.dt
        damping = math.exp(-self.model.config.damping_rate * dt) if self.model.config.damping_rate else 1.0
        mode = _INIT_MODES[self.config.initialization]
        gravity_step = self.model.config.gravity * (dt * dt)
        if inertial_out is None:
            inertial_out = torch.empty_like(state.positions)
        if target_out is None:
            target_out = inertial_out if mode == 0 else torch.empty_like(state.positions)
        prev_vel = state.velocity if state.previous_velocity is None else state.previous_velocity
        with wp.ScopedStream(warp_stream(state.positions.device), sync_enter=False, sync_exit=False):
            self._launcher.launch(
                _predict_step,
                len(state.positions),
                [
                    (state.positions, wp.vec3),
                    (state.velocity, wp.vec3),
                    (prev_vel, wp.vec3),
                    float(dt * damping),
                    float(dt),
                    float(gravity_step),
                    int(mode),
                    (inertial_out, wp.vec3),
                    (target_out, wp.vec3),
                ],
            )
        if self.has_pins:
            inertial_out[self.pin_indices] = control.pin_targets
            if target_out is not inertial_out:
                target_out[self.pin_indices] = control.pin_targets
        if self.lines is not None:
            self.lines.begin(inertial_out, target_out)
        if self.loss is not None:  # before the bodies begin their step: it changes their speeds
            self.loss.act(self, state.positions, state.velocity, damping, (inertial_out, target_out))
        return inertial_out, target_out

    def take_flight(self):
        if self.flight is None:
            self.flight = Flight(self)
        return self.flight

    @torch.no_grad()
    def prepare(self, state: State, control: Control):
        if control.attachment_targets is not None and isinstance(self.energy, StitchEnergy):
            self.energy.targets = control.attachment_targets
        if self.prescribe_pins and self.has_pins:
            state.positions = self.constrain(state.positions, control)
        if self.body_query is not None:
            seen = state.positions if self.lines is None else self.lines.ahead(self.model.config, state)
            state.body_contact = self.body_query.query(seen, control.body_next, control.body_current)
        else:
            state.body_contact = None
        if state.previous_velocity is None:
            state.previous_velocity = state.velocity.clone()
        state.inertial, target = self.predict(state, control)
        if self.bodies is not None:
            self.bodies.begin(self.model.config, {id(a): a for a in (state.inertial, target)}.values())
        if self.dat is None:
            if self.model.config.cloth_contact_stiffness == 0.0:
                state.collision_snapshot = ContactSnapshot(target.detach(), self._empty_pairs)
            else:
                state.collision_snapshot = self.detect(target)
            state.candidate = target.detach()
        else:
            if not self.config.reuse_contacts or state.collision_snapshot is None:
                state.collision_snapshot = self.detect(state.positions)
            if target is not state.inertial:
                state.candidate = state.positions.detach()
                flight = self.take_flight()
                flight.look(state.positions, target)
                far = bool(flight.far[0])
                if far:
                    flight.plan(state.positions, target)
                    far = bool(flight.flies[0])
                if far:  # it flies before the first move instead of after it, as in the recorded graph
                    state.candidate = torch.empty_like(state.positions)
                    flight.fly(state.positions, state.inertial, target, state.candidate)
                    if self.body_query is not None:
                        state.body_contact = self.body_query.query(state.candidate, control.body_next, control.body_current)
                    state.collision_snapshot = self.detect(state.candidate)
                for k in range(OPENING):
                    if self.bodies is not None and (k > 0 or far):
                        self.bodies.go_on()
                    projection = self.dat.project(state.collision_snapshot, target, state.candidate, bodies=self.bodies, lines=self.lines)
                    state.candidate = projection.positions.detach()
                    if not projection.needs_refresh[0]:
                        break
                    state.collision_snapshot = self.detect(state.candidate)
            else:
                state.candidate = self._truncate(state, state.inertial).detach()
        state.iteration = 0
        if state.history is None:
            state.history = self.network.initial_history(state.positions[None])
        state.history = replace(state.history, log_scale=self.open_log_scale(state.positions, state.history.log_scale))

    def network_inputs(self, state: State, candidate, *, body_stiffness=None, cloth_stiffness=None):
        gradient = self.energy.gradient(
            candidate,
            state.inertial,
            state.positions,
            state.body_contact,
            cloth_pairs=state.collision_snapshot.contacts,
            cloth_stiffness=cloth_stiffness,
            body_stiffness=body_stiffness,
            reference=state.collision_snapshot.reference,
        )
        self.full_gradient = gradient  # also on pinned points
        return {
            "gradient": gradient[None],
            "history": state.history,
            "pinned": self.model.pinned,
            "graph": self.graph,
            "most_cut": self.most_cut,
        }

    def evaluate_update(self, state, control, update, history, *, body_stiffness=None,
                        cloth_stiffness=None, compute_energy=True) -> StepResult:
        current = state.candidate.detach()
        if self.network.training:
            proposal = current + update[0]
        else:
            clock = torch.tensor([state.iteration, 0, self.config.iterations], dtype=torch.int32, device=current.device)
            proposal = self.guard.propose(self.inference_network(), state.history, history, update[0], current,
                                          self.model.pinned, clock)
        proposal = self.constrain(proposal, control)
        if self.bodies is not None:
            self.bodies.solve(self, current, state.positions, self.full_gradient, state.body_contact,
                              state.collision_snapshot.contacts, None, proposal)
        if self.lines is not None:
            self.lines.solve(self, current, state.positions, self.full_gradient, state.body_contact, state.collision_snapshot.contacts,
                             None, proposal)
        proposal = self._truncate(state, proposal)
        energy = None
        terms = {}
        if compute_energy:
            energy, terms = self.energy.evaluate(
                proposal,
                state.inertial,
                state.positions,
                state.body_contact,
                cloth_pairs=state.collision_snapshot.contacts,
                cloth_stiffness=cloth_stiffness,
                body_stiffness=body_stiffness,
            )
        next_history = History(
            history.last_gradient,
            (proposal - current)[None],
            self.clamp_log_scale(history.log_scale),
        )
        return StepResult(proposal, next_history, energy, terms)

    def network_update(self, inputs):
        network = self.network if self.network.training else self.inference_network()
        return network(**inputs)

    def iterate(self, state: State, control: Control, *, body_stiffness=None,
                cloth_stiffness=None, compute_energy=True) -> StepResult:
        inputs = self.network_inputs(
            state,
            state.candidate.detach(),
            body_stiffness=body_stiffness,
            cloth_stiffness=cloth_stiffness,
        )
        update, history = self.network_update(inputs)
        return self.evaluate_update(
            state,
            control,
            update,
            history,
            body_stiffness=body_stiffness,
            cloth_stiffness=cloth_stiffness,
            compute_energy=compute_energy,
        )

    @torch.no_grad()
    def accept(self, state: State, result: StepResult):
        state.candidate = result.positions.detach()
        state.history = result.history.detach()
        state.iteration += 1

    @torch.no_grad()
    def finish(self, state: State, *, velocity: torch.Tensor | None = None):
        if velocity is None:
            velocity = (state.candidate - state.positions) / self.model.config.dt
        if self.bodies is not None:
            self.bodies.finish(self.model.config.dt)
        state.previous_velocity = state.velocity.detach()
        state.velocity = velocity.detach()
        state.positions = state.candidate.detach()
        state.candidate = None
        state.inertial = None
        if not self.config.reuse_contacts:
            state.collision_snapshot = None
        state.body_contact = None
        state.iteration = 0
        state.frame += 1

    @torch.no_grad()
    def step(self, state: State, control: Control, *, body_stiffness=None, cloth_stiffness=None,
             compute_energy=True):
        if self.config.cuda_graph and not self.network.training:
            from .graph import _LIMIT, _OVERFLOW, ITER_INDEX

            self.inference_network()
            graph = self.iteration_graph
            key = (body_stiffness, cloth_stiffness)
            if graph is not None and graph.is_resident(state, key):
                overflowed = graph.run_resident_batch([control], do_finish_last=not compute_energy)
                if not overflowed:
                    return self._finalize_resident(
                        graph, state, 1,
                        body_stiffness=body_stiffness,
                        cloth_stiffness=cloth_stiffness,
                        compute_energy=compute_energy,
                    )
                if graph.last_status[_OVERFLOW]:  # no step was made: the state had too many contacts (enter)
                    graph.resident = state.collision_snapshot = None
                    return self.step(state, control, body_stiffness=body_stiffness, cloth_stiffness=cloth_stiffness,
                                     compute_energy=compute_energy)
                # Capacity overflowed inside the resident graph: rebuild and finish on host.
                state.iteration = graph.last_status[ITER_INDEX]
                state.positions = graph.state.positions.clone()
                state.velocity = graph.state.velocity.clone()
                state.previous_velocity = graph.state.previous_velocity.clone()
                graph.store(state, materialize_snapshot=False)
                if control.attachment_targets is not None and isinstance(self.energy, StitchEnergy):
                    self.energy.targets = control.attachment_targets
                state.collision_snapshot = self.detect(state.candidate)
                return self._step_graph(
                    state, control, limit=graph.last_status[_LIMIT],
                    body_stiffness=body_stiffness,
                    cloth_stiffness=cloth_stiffness,
                    compute_energy=compute_energy,
                )
            self.prepare(state, control)
            return self._step_graph(
                state, control,
                body_stiffness=body_stiffness,
                cloth_stiffness=cloth_stiffness,
                compute_energy=compute_energy,
            )

        self.prepare(state, control)
        for iteration in range(self.config.iterations):
            is_last = iteration == self.config.iterations - 1
            result = self.iterate(
                state, control,
                body_stiffness=body_stiffness,
                cloth_stiffness=cloth_stiffness,
                compute_energy=is_last and compute_energy,
            )
            self.accept(state, result)
        self.finish(state)
        return scalar_terms(result.terms) if compute_energy else {}

    def _finalize_resident(self, graph, state, steps, *, body_stiffness, cloth_stiffness, compute_energy):
        terms = {}
        if compute_energy:
            _, raw_terms = graph.energy.evaluate(
                graph.state.candidate,
                graph.state.inertial,
                graph.state.positions,
                graph.body,
                cloth_pairs=graph.active_pairs(),
                body_stiffness=body_stiffness,
                cloth_stiffness=cloth_stiffness,
            )
            terms = scalar_terms(raw_terms)
            dt = self.model.config.dt
            graph.state.previous_velocity.copy_(graph.state.velocity)
            graph.state.velocity.copy_((graph.state.candidate - graph.state.positions) / dt)
            graph.state.positions.copy_(graph.state.candidate)
            graph.store_snapshot(state)
        else:
            # Latest contact snapshot remains resident inside `graph`; clear host snapshot so it cannot go stale.
            state.collision_snapshot = None
        state.positions = graph.state.positions.clone()
        state.velocity = graph.state.velocity.clone()
        state.previous_velocity = graph.state.previous_velocity.clone()
        state.history = graph.state.history.clone()
        state.candidate = None
        state.inertial = None
        state.body_contact = None
        state.iteration = 0
        state.frame += steps
        graph.mark_resident(state)
        return terms

    @torch.no_grad()
    def step_many(self, state: State, controls, *, body_stiffness=None, cloth_stiffness=None,
                  compute_last_energy=False):
        if not controls:
            return {}
        if len(controls) > 1 and self.config.cuda_graph and not self.network.training:
            self.inference_network()
            key = (body_stiffness, cloth_stiffness)
            graph = self.iteration_graph
            if graph is None or not graph.is_resident(state, key):
                first, *controls = controls
                self.step(
                    state, first,
                    body_stiffness=body_stiffness,
                    cloth_stiffness=cloth_stiffness,
                    compute_energy=False,
                )
                graph = self.iteration_graph
            if graph is not None and graph.is_resident(state, key):
                overflowed = graph.run_resident_batch(controls, do_finish_last=not compute_last_energy)
                if not overflowed:
                    return self._finalize_resident(
                        graph, state, len(controls),
                        body_stiffness=body_stiffness,
                        cloth_stiffness=cloth_stiffness,
                        compute_energy=compute_last_energy,
                    )
                # Overflowed: drop resident state and clear any outdated host snapshot before replaying.
                graph.resident = None
                graph.snapshot_source = None
                state.collision_snapshot = None

        terms = {}
        for index, control in enumerate(controls, 1):
            terms = self.step(
                state, control,
                body_stiffness=body_stiffness,
                cloth_stiffness=cloth_stiffness,
                compute_energy=compute_last_energy and index == len(controls),
            )
        return terms

    def _step_graph(self, state, control, *, limit=0, body_stiffness, cloth_stiffness, compute_energy):
        """limit: how many iterations the step has been given, if it has begun: more than usual after some solves (linear.py)."""
        from .graph import _LIMIT, IterationGraph

        key = (body_stiffness, cloth_stiffness)
        graph = self.iteration_graph
        loaded = False
        if state.iteration == 0:
            limit = self.config.iterations
        while state.iteration < limit:
            if graph is None or graph.key != key or not graph.fits(state.collision_snapshot):
                if loaded:
                    graph.store(state)
                graph = IterationGraph(
                    self, state, control,
                    body_stiffness=body_stiffness,
                    cloth_stiffness=cloth_stiffness,
                )
                self.iteration_graph = graph
                loaded = False
            if not loaded:
                graph.load(state, control)
                loaded = True
            else:
                graph.load_snapshot(state.collision_snapshot)
            state.iteration, refresh = graph.run(limit)
            if state.iteration > 0:  # else the step begins anew, and may be given more again
                limit = graph.last_status[_LIMIT]
            state.candidate = graph.state.candidate
            if refresh:
                state.collision_snapshot = self.detect(state.candidate)

        materialize = compute_energy or not graph.prepare_in_graph
        graph.store(state, materialize_snapshot=materialize)
        can_reside = graph.prepare_in_graph and graph.fits(state.collision_snapshot)
        terms = {}
        if compute_energy:
            _, terms = self.energy.evaluate(
                state.candidate,
                state.inertial,
                state.positions,
                state.body_contact,
                cloth_pairs=state.collision_snapshot.contacts,
                body_stiffness=body_stiffness,
                cloth_stiffness=cloth_stiffness,
            )
        self.finish(state)
        graph.keep_speed(state.velocity, state.previous_velocity)
        if can_reside:
            if not materialize:
                state.collision_snapshot = None
            graph.state.positions.copy_(state.positions)
            graph.state.velocity.copy_(state.velocity)
            graph.state.previous_velocity.copy_(state.previous_velocity)
            graph.mark_resident(state)
        return scalar_terms(terms) if compute_energy else {}
