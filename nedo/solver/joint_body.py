from dataclasses import replace
from weakref import proxy

import torch
import triton
import warp as wp

from ..collision.hash import GridQuery
from ..collision.joint import BodyDAT
from ..energy import StitchEnergy, cross_contact, scalar_terms
from ..energy.contact import _pack_and_drift, _reset_cross_stats
from ..state import ContactPairs, ContactSnapshot, History, State
from ..warp_utils import from_torch, recording, stream_from_torch

wp.set_module_options({"enable_backward": False})

# JointIterationGraph status buffer layout.
_J_ITER = wp.constant(0)
_J_LIMIT = wp.constant(1)
_J_OVERFLOW = wp.constant(2)
_J_UPDATES = wp.constant(3)
_J_STEP_DETS = wp.constant(4)
_J_STATUS_SIZE = 5


@wp.kernel
def _jpack_two(a: wp.array[wp.vec3], b: wp.array[wp.vec3], out: wp.array[wp.vec3], nv: int):
    i = wp.tid()
    if i < nv:
        out[i] = a[i]
    else:
        out[i] = b[i - nv]


@wp.kernel
def _jpack_proposal(cand: wp.array[wp.vec3], upd: wp.array[wp.vec3],
                    body_target: wp.array[wp.vec3], out: wp.array[wp.vec3], nv: int):
    i = wp.tid()
    if i < nv:
        out[i] = cand[i] + upd[i]
    else:
        out[i] = body_target[i - nv]


@wp.kernel
def _jcheck_interval(status: wp.array[int], refresh_flag: wp.array[int], interval: int):
    refresh_flag[0] = wp.int32(interval > 0 and status[_J_UPDATES] >= interval)


@wp.kernel
def _jinit_post_dat(
    dat_out: wp.array[wp.vec3], frame_body: wp.array[wp.vec3],
    candidate: wp.array[wp.vec3], body_pos: wp.array[wp.vec3],
    body_surface: wp.array[int], dat_flags: wp.array[int],
    status: wp.array[int], condition: wp.array[int],
    refresh_flag: wp.array[int], body_dirty_flag: wp.array[int],
    has_unused: int, nv: int,
):
    i = wp.tid()
    if i < nv:
        candidate[i] = dat_out[i]
    else:
        j = i - nv
        if has_unused != 0 and body_surface[j] == 0:
            body_pos[j] = frame_body[j]
        else:
            body_pos[j] = dat_out[i]
    if i == 0:
        status[_J_ITER] = 0
        status[_J_UPDATES] += 1
        refresh_flag[0] = wp.int32(dat_flags[0] != 0 and status[_J_OVERFLOW] == 0)
        body_dirty_flag[0] = 1
        condition[0] = wp.int32(status[_J_LIMIT] > 0 and status[_J_OVERFLOW] == 0)


@wp.kernel
def _jaccept_iter(
    dat_out: wp.array[wp.vec3],
    candidate: wp.array[wp.vec3], body_pos: wp.array[wp.vec3], body_target: wp.array[wp.vec3],
    body_surface: wp.array[int],
    grad_src: wp.array[wp.vec3], scale_src: wp.array[wp.vec3],
    last_grad: wp.array[wp.vec3], last_upd: wp.array[wp.vec3], log_scale: wp.array[wp.vec3],
    dat_flags: wp.array[int],
    has_unused: int, max_log_scale: float, nv: int,
):
    i = wp.tid()
    if i < nv:
        p = dat_out[i]
        last_upd[i] = p - candidate[i]
        last_grad[i] = grad_src[i]
        candidate[i] = p
        if i < log_scale.shape[0]:
            s = scale_src[i]
            log_scale[i] = wp.vec3(
                wp.min(s[0], max_log_scale),
                wp.min(s[1], max_log_scale),
                wp.min(s[2], max_log_scale),
            )
    else:
        j = i - nv
        old_b = body_pos[j]
        if has_unused != 0:
            new_b = body_target[j] if body_surface[j] == 0 else dat_out[i]
            if new_b[0] != old_b[0] or new_b[1] != old_b[1] or new_b[2] != old_b[2]:
                dat_flags[1] = 1
            body_pos[j] = new_b
        else:
            body_pos[j] = dat_out[i]


@wp.kernel
def _jadvance_flags(
    dat_flags: wp.array[int], status: wp.array[int], condition: wp.array[int],
    refresh_flag: wp.array[int], body_dirty_flag: wp.array[int], interval: int,
):
    status[_J_ITER] += 1
    status[_J_UPDATES] += 1
    need_ref = dat_flags[0] != 0 or (interval > 0 and status[_J_UPDATES] >= interval)
    refresh_flag[0] = wp.int32(need_ref)
    body_dirty_flag[0] = wp.int32(dat_flags[1] != 0)
    condition[0] = wp.int32(status[_J_ITER] < status[_J_LIMIT] and status[_J_OVERFLOW] == 0)


@wp.kernel
def _jcheck_refresh(safe: wp.array[int], status: wp.array[int],
                    condition: wp.array[int], refresh_flag: wp.array[int]):
    if safe[0] != 0:
        status[_J_UPDATES] = 0
        status[_J_STEP_DETS] += 1
        refresh_flag[0] = 0
    else:
        status[_J_OVERFLOW] = 1
        condition[0] = 0


@wp.kernel
def _jfinish_step(
    candidate: wp.array[wp.vec3], positions: wp.array[wp.vec3],
    velocity: wp.array[wp.vec3], previous_velocity: wp.array[wp.vec3],
    status: wp.array[int], finish_flag: wp.array[int], dt: float,
):
    if finish_flag[0] == 0 or status[_J_OVERFLOW] != 0:
        return
    i = wp.tid()
    previous_velocity[i] = velocity[i]
    velocity[i] = (candidate[i] - positions[i]) / dt
    positions[i] = candidate[i]


def _alloc_pair_buf(vt_cap: int, ee_cap: int, device, bucket_ends: torch.Tensor, radius: float) -> ContactPairs:
    v_buf = torch.empty((2, vt_cap), dtype=torch.int32, device=device)
    e_buf = torch.empty((2, ee_cap), dtype=torch.int32, device=device)
    return ContactPairs(v_buf[0], v_buf[1], e_buf[0], e_buf[1],
                        bucket_ends=bucket_ends, bucket_radius=radius)


class JointIterationGraph:
    """Captured CUDA Graph executing a full coupled cloth+body JointBody.step() on GPU."""

    def __init__(self, jb: "JointBody", state: State, control):
        self.jb = proxy(jb)
        self.solver = proxy(jb.solver)
        self.joint = jb.joint
        self.network = jb.solver.inference_network()
        device = state.positions.device
        self.device = device
        self.nv = jb.joint.nv
        self.nb = len(jb.positions)
        self.total_verts = self.nv + self.nb
        self.has_unused = int(jb.joint.has_unused_vertices)
        self.interval = int(jb.config.refresh_interval) if jb.config.refresh_interval is not None else 0
        self.pair_stiffness = float(jb.config.pair_contact_stiffness)
        self.pair_radius = (jb.solver.model.config.body_contact_radius
                            if jb.config.pair_contact_radius is None
                            else float(jb.config.pair_contact_radius))
        self.track_from = -1 if jb.joint.has_unused_vertices else self.nv
        self.body_surface_i32 = jb.joint.body_surface.to(torch.int32).contiguous()

        prev_vel = state.velocity if state.previous_velocity is None else state.previous_velocity
        self.state = State(
            state.positions.clone(),
            state.velocity.clone(),
            previous_velocity=prev_vel.clone(),
            history=state.history.clone(),
            candidate=state.candidate.clone(),
            inertial=state.inertial.clone(),
        )
        self.init_target = torch.empty_like(state.positions)
        self.control = replace(
            control,
            body_current=control.body_current.clone(),
            body_next=control.body_next.clone(),
            pin_targets=None if control.pin_targets is None else control.pin_targets.clone(),
        )
        self.frame_body = jb.positions.clone()
        self.body_pos = jb.positions.clone()
        self.body_target = control.body_next.clone()
        self.previous = torch.empty((self.total_verts, 3), dtype=torch.float32, device=device)
        self.combined = torch.empty((self.total_verts, 3), dtype=torch.float32, device=device)
        self.proposal = torch.empty((self.total_verts, 3), dtype=torch.float32, device=device)
        self.dat_out = torch.empty((self.total_verts, 3), dtype=torch.float32, device=device)
        self.dat_flags = torch.zeros(2, dtype=torch.int32, device=device)
        self.reference = torch.empty((self.total_verts, 3), dtype=torch.float32, device=device)
        self.cloth_reference = self.reference[:self.nv]

        self.body_contact = jb.body_contact
        self.prev_faces = jb.prev_faces
        self.solver.body_query.invalidate_cache(self.prev_faces)

        if isinstance(jb.solver.energy, StitchEnergy):
            base_stitch = jb.solver.energy
            self.energy = StitchEnergy(
                base_stitch.base, base_stitch.indices, base_stitch.ratios,
                base_stitch.stiffness, base_stitch.attachment_ids, base_stitch.attachment_stiffness,
            )
            if jb.targets is not None:
                self.energy.targets = jb.targets(self.body_pos).clone()
            else:
                self.energy.targets = None if base_stitch.targets is None else base_stitch.targets.clone()
        else:
            self.energy = jb.solver.energy

        # Fixed-capacity 16-bucketed pair buffers sized with 2x headroom over current counts.
        rad = float(jb.joint.dat.query_radius)
        snap_all = jb.joint.snapshot.contacts
        snap_cloth = jb.joint.cloth_snapshot.contacts
        snap_cross = jb.joint.cross_pairs
        all_vt_cap = max(2 * triton.next_power_of_2(max(len(snap_all.vertex_ids), 1)), 262144)
        all_ee_cap = max(2 * triton.next_power_of_2(max(len(snap_all.edge_a), 1)), 524288)
        cloth_vt_cap = max(2 * triton.next_power_of_2(max(len(snap_cloth.vertex_ids), 1)), 262144)
        cloth_ee_cap = max(2 * triton.next_power_of_2(max(len(snap_cloth.edge_a), 1)), 524288)
        cross_vt_cap = max(2 * triton.next_power_of_2(max(len(snap_cross.vertex_ids), 1)), 65536)
        cross_ee_cap = max(2 * triton.next_power_of_2(max(len(snap_cross.edge_a), 1)), 131072)

        self.all_bends = torch.zeros(32, dtype=torch.int32, device=device)
        self.cloth_bends = torch.zeros(32, dtype=torch.int32, device=device)
        self.cross_bends = torch.zeros(32, dtype=torch.int32, device=device)
        self.all_pairs = _alloc_pair_buf(all_vt_cap, all_ee_cap, device, self.all_bends, rad)
        self.cloth_pairs = _alloc_pair_buf(cloth_vt_cap, cloth_ee_cap, device, self.cloth_bends, rad)
        self.cross_pairs = _alloc_pair_buf(cross_vt_cap, cross_ee_cap, device, self.cross_bends, rad)
        self.all_snapshot = ContactSnapshot(self.reference, self.all_pairs)

        self.jcounts = torch.zeros(6, dtype=torch.int32, device=device)
        self.all_pair_counts = self.jcounts[0:2]
        self.cloth_pair_counts = self.jcounts[2:4]
        self.safe_flag = torch.ones(1, dtype=torch.int32, device=device)
        self.status = torch.zeros(_J_STATUS_SIZE, dtype=torch.int32, device=device)
        self.condition = torch.ones(1, dtype=torch.int32, device=device)
        self.refresh_flag = torch.zeros(1, dtype=torch.int32, device=device)
        self.body_dirty_flag = torch.ones(1, dtype=torch.int32, device=device)
        self.init_flag = torch.ones(1, dtype=torch.int32, device=device)
        self.finish_flag = torch.ones(1, dtype=torch.int32, device=device)

        self.status_wp = wp.from_torch(self.status)
        self.condition_wp = wp.from_torch(self.condition)
        self.refresh_flag_wp = wp.from_torch(self.refresh_flag)
        self.body_dirty_flag_wp = wp.from_torch(self.body_dirty_flag)
        self.init_flag_wp = wp.from_torch(self.init_flag)
        self.finish_flag_wp = wp.from_torch(self.finish_flag)
        self.safe_flag_wp = wp.from_torch(self.safe_flag)
        self.dat_flags_wp = wp.from_torch(self.dat_flags)
        self.body_surface_wp = wp.from_torch(self.body_surface_i32)

        # Ensure cross_contact drift buffers exist before capture.
        if not hasattr(jb.joint, "_cross_drift_stats"):
            jb.joint._cross_drift_stats = torch.zeros(8, dtype=torch.int32, device=device)
            jb.joint._cross_empty_i32 = torch.empty(0, dtype=torch.int32, device=device)
        sm_count = torch.cuda.get_device_properties(device).multi_processor_count
        self.cross_fixed_grid = sm_count * 4 * 256

        source_query = jb.joint.detector.captured_query
        eng_vt = max(source_query.capacities[0], all_vt_cap)
        eng_ee = max(source_query.capacities[1], all_ee_cap)
        self.query = GridQuery(
            jb.joint.detector, source_query.positions, source_query.radius, source_query.epsilon,
            (eng_vt, eng_ee), capture=False,
        )
        self.resident = False
        self._capture(state, control)

    def load_snapshots_from_joint(self):
        joint = self.joint
        self.reference.copy_(joint.snapshot.reference)
        for dst, src in zip(self.all_pairs.tensors(), joint.snapshot.contacts.tensors()):
            dst[:len(src)].copy_(src)
        for dst, src in zip(self.cloth_pairs.tensors(), joint.cloth_snapshot.contacts.tensors()):
            dst[:len(src)].copy_(src)
        for dst, src in zip(self.cross_pairs.tensors(), joint.cross_pairs.tensors()):
            dst[:len(src)].copy_(src)
        self.all_bends.copy_(joint.snapshot.contacts.bucket_ends)
        self.cloth_bends.copy_(joint.cloth_snapshot.contacts.bucket_ends)
        self.cross_bends.copy_(joint.cross_pairs.bucket_ends)
        self.jcounts[0].fill_(len(joint.snapshot.contacts.vertex_ids))
        self.jcounts[1].fill_(len(joint.snapshot.contacts.edge_a))
        self.jcounts[2].fill_(len(joint.cloth_snapshot.contacts.vertex_ids))
        self.jcounts[3].fill_(len(joint.cloth_snapshot.contacts.edge_a))
        self.jcounts[4].fill_(len(joint.cross_pairs.vertex_ids))
        self.jcounts[5].fill_(len(joint.cross_pairs.edge_a))
        self.status[_J_UPDATES].fill_(joint.updates)

    def load_state(self, state: State, control, body_pos: torch.Tensor):
        prev_vel = state.velocity if state.previous_velocity is None else state.previous_velocity
        targets = [
            self.state.positions, self.state.velocity, self.state.previous_velocity,
            self.state.history.last_gradient, self.state.history.last_update, self.state.history.log_scale,
            self.state.candidate, self.state.inertial,
            self.body_pos, self.body_target, self.control.body_current, self.control.body_next,
        ]
        sources = [
            state.positions, state.velocity, prev_vel,
            state.history.last_gradient, state.history.last_update, state.history.log_scale,
            state.candidate, state.inertial,
            body_pos, control.body_next, control.body_current, control.body_next,
        ]
        if control.pin_targets is not None and self.control.pin_targets is not None:
            targets.append(self.control.pin_targets)
            sources.append(control.pin_targets)
        torch._foreach_copy_(targets, sources)

    def _refit_and_targets(self):
        bq = self.solver.body_query
        bq.refit(self.body_pos, merged=len(bq.components) == 1)
        if self.jb.targets is not None and self.energy.targets is not None:
            self.energy.targets.copy_(self.jb.targets(self.body_pos))

    def _refresh_joint(self):
        wp.launch(_jpack_two, self.total_verts, inputs=[
            from_torch(self.state.candidate, dtype=wp.vec3),
            from_torch(self.body_pos, dtype=wp.vec3),
            from_torch(self.reference, dtype=wp.vec3),
            self.nv,
        ])
        self.query.positions.copy_(self.reference)
        self.query.calculate()
        self.query.counting.partition_joint_into(
            self.all_pairs, self.cloth_pairs, self.cross_pairs,
            self.all_bends, self.cloth_bends, self.cross_bends,
            self.jcounts, self.safe_flag,
            self.nv, self.joint.nf, self.joint.ne, self.joint.surface_mask_i32,
        )
        wp.launch(_jcheck_refresh, 1, inputs=[
            self.safe_flag_wp, self.status_wp, self.condition_wp, self.refresh_flag_wp,
        ])

    def _step_init(self):
        self.frame_body.copy_(self.body_pos)
        if self.pair_stiffness:
            wp.launch(_jpack_two, self.total_verts, inputs=[
                from_torch(self.state.positions, dtype=wp.vec3),
                from_torch(self.frame_body, dtype=wp.vec3),
                from_torch(self.previous, dtype=wp.vec3),
                self.nv,
            ])
        self.solver.predict(self.state, self.control,
                            inertial_out=self.state.inertial, target_out=self.init_target)
        if self.interval > 0:
            wp.launch(_jcheck_interval, 1, inputs=[self.status_wp, self.refresh_flag_wp, self.interval])
            wp.capture_if(self.refresh_flag_wp, self._refresh_joint_from_positions, stream=self._cap_stream)
        wp.launch(_jpack_two, self.total_verts, inputs=[
            from_torch(self.state.positions, dtype=wp.vec3),
            from_torch(self.frame_body, dtype=wp.vec3),
            from_torch(self.combined, dtype=wp.vec3),
            self.nv,
        ])
        wp.launch(_jpack_two, self.total_verts, inputs=[
            from_torch(self.init_target, dtype=wp.vec3),
            from_torch(self.frame_body, dtype=wp.vec3),
            from_torch(self.proposal, dtype=wp.vec3),
            self.nv,
        ])
        self.joint.dat.project(
            self.all_snapshot, self.proposal, self.combined,
            pair_counts=self.all_pair_counts,
            positions_out=self.dat_out, refresh_out=self.dat_flags,
            track_moved_from=self.track_from,
        )
        wp.launch(_jinit_post_dat, self.total_verts, inputs=[
            from_torch(self.dat_out, dtype=wp.vec3),
            from_torch(self.frame_body, dtype=wp.vec3),
            from_torch(self.state.candidate, dtype=wp.vec3),
            from_torch(self.body_pos, dtype=wp.vec3),
            self.body_surface_wp, self.dat_flags_wp,
            self.status_wp, self.condition_wp, self.refresh_flag_wp, self.body_dirty_flag_wp,
            self.has_unused, self.nv,
        ])
        wp.capture_if(self.refresh_flag_wp, self._refresh_joint, stream=self._cap_stream)

    def _refresh_joint_from_positions(self):
        wp.launch(_jpack_two, self.total_verts, inputs=[
            from_torch(self.state.positions, dtype=wp.vec3),
            from_torch(self.frame_body, dtype=wp.vec3),
            from_torch(self.reference, dtype=wp.vec3),
            self.nv,
        ])
        self.query.positions.copy_(self.reference)
        self.query.calculate()
        self.query.counting.partition_joint_into(
            self.all_pairs, self.cloth_pairs, self.cross_pairs,
            self.all_bends, self.cloth_bends, self.cross_bends,
            self.jcounts, self.safe_flag,
            self.nv, self.joint.nf, self.joint.ne, self.joint.surface_mask_i32,
        )
        wp.launch(_jcheck_refresh, 1, inputs=[
            self.safe_flag_wp, self.status_wp, self.condition_wp, self.refresh_flag_wp,
        ])

    def _iteration(self):
        solver = self.solver
        wp.capture_if(self.body_dirty_flag_wp, self._refit_and_targets, stream=self._cap_stream)
        solver.body_query.query_into(
            self.state.candidate, self.body_pos, self.frame_body, self.body_contact,
            max_dist=self.jb.body_max_dist, cull_radius=self.jb.body_max_dist,
            prev_faces=self.prev_faces, refit=False,
        )
        grad = self.energy.gradient(
            self.state.candidate, self.state.inertial, self.state.positions, self.body_contact,
            cloth_pairs=self.cloth_pairs, pair_counts=self.cloth_pair_counts,
            reference=self.cloth_reference,
        )
        if self.pair_stiffness:
            wp.launch(_reset_cross_stats, 1, inputs=[from_torch(self.joint._cross_drift_stats)])
            wp.launch(_pack_and_drift, ((self.total_verts + 255) // 256) * 256, inputs=[
                from_torch(self.state.candidate, dtype=wp.vec3),
                from_torch(self.body_pos, dtype=wp.vec3),
                from_torch(self.reference, dtype=wp.vec3),
                from_torch(self.combined, dtype=wp.vec3),
                from_torch(self.joint._cross_drift_stats),
                self.nv, self.total_verts,
            ])
            cross_contact(
                self.joint, self.state.candidate, self.body_pos, self.pair_stiffness,
                gradient=True, previous=self.previous, radius=self.pair_radius,
                friction=solver.model.material.friction, current=self.combined, out=grad,
                pairs=self.cross_pairs, reference=self.reference,
                fixed_grid=self.cross_fixed_grid, precomputed_drift=True,
            )
        else:
            wp.launch(_jpack_two, self.total_verts, inputs=[
                from_torch(self.state.candidate, dtype=wp.vec3),
                from_torch(self.body_pos, dtype=wp.vec3),
                from_torch(self.combined, dtype=wp.vec3),
                self.nv,
            ])

        update, history = self.network(
            gradient=grad[None], history=self.state.history,
            pinned=solver.model.pinned, graph=solver.graph,
        )
        wp.launch(_jpack_proposal, self.total_verts, inputs=[
            from_torch(self.state.candidate, dtype=wp.vec3),
            from_torch(update[0], dtype=wp.vec3),
            from_torch(self.body_target, dtype=wp.vec3),
            from_torch(self.proposal, dtype=wp.vec3),
            self.nv,
        ])
        self.joint.dat.project(
            self.all_snapshot, self.proposal, self.combined,
            pair_counts=self.all_pair_counts,
            positions_out=self.dat_out, refresh_out=self.dat_flags,
            track_moved_from=self.track_from,
        )
        wp.launch(_jaccept_iter, self.total_verts, inputs=[
            from_torch(self.dat_out, dtype=wp.vec3),
            from_torch(self.state.candidate, dtype=wp.vec3),
            from_torch(self.body_pos, dtype=wp.vec3),
            from_torch(self.body_target, dtype=wp.vec3),
            self.body_surface_wp,
            from_torch(history.last_gradient[0], dtype=wp.vec3),
            from_torch(history.log_scale[0], dtype=wp.vec3),
            from_torch(self.state.history.last_gradient[0], dtype=wp.vec3),
            from_torch(self.state.history.last_update[0], dtype=wp.vec3),
            from_torch(self.state.history.log_scale[0], dtype=wp.vec3),
            self.dat_flags_wp,
            self.has_unused, 1.0e30 if solver.max_log_scale is None else float(solver.max_log_scale), self.nv,
        ])
        wp.launch(_jadvance_flags, 1, inputs=[
            self.dat_flags_wp, self.status_wp, self.condition_wp,
            self.refresh_flag_wp, self.body_dirty_flag_wp, self.interval,
        ])
        wp.capture_if(self.refresh_flag_wp, self._refresh_joint, stream=self._cap_stream)

    def _launch_finish(self):
        wp.launch(_jfinish_step, self.nv, inputs=[
            from_torch(self.state.candidate, dtype=wp.vec3),
            from_torch(self.state.positions, dtype=wp.vec3),
            from_torch(self.state.velocity, dtype=wp.vec3),
            from_torch(self.state.previous_velocity, dtype=wp.vec3),
            self.status_wp, self.finish_flag_wp, float(self.solver.model.config.dt),
        ])

    def _warmup(self, state, control):
        self.load_state(state, control, self.jb.positions)
        self.load_snapshots_from_joint()
        self.status[_J_LIMIT].fill_(self.solver.config.iterations)
        self._refit_and_targets()
        self.solver.body_query.query_into(
            self.state.candidate, self.body_pos, self.frame_body, self.body_contact,
            max_dist=self.jb.body_max_dist, cull_radius=self.jb.body_max_dist,
            prev_faces=self.prev_faces, refit=False,
        )
        self._step_init_eager()
        self._iteration_eager()
        self._refresh_joint()
        self.finish_flag.zero_()
        self._launch_finish()
        self.load_state(state, control, self.jb.positions)
        self.load_snapshots_from_joint()
        self.solver.body_query.invalidate_cache(self.prev_faces)
        self._refit_and_targets()

    def _step_init_eager(self):
        self.frame_body.copy_(self.body_pos)
        if self.pair_stiffness:
            wp.launch(_jpack_two, self.total_verts, inputs=[
                from_torch(self.state.positions, dtype=wp.vec3),
                from_torch(self.frame_body, dtype=wp.vec3),
                from_torch(self.previous, dtype=wp.vec3),
                self.nv,
            ])
        self.solver.predict(self.state, self.control,
                            inertial_out=self.state.inertial, target_out=self.init_target)
        wp.launch(_jpack_two, self.total_verts, inputs=[
            from_torch(self.state.positions, dtype=wp.vec3),
            from_torch(self.frame_body, dtype=wp.vec3),
            from_torch(self.combined, dtype=wp.vec3),
            self.nv,
        ])
        wp.launch(_jpack_two, self.total_verts, inputs=[
            from_torch(self.init_target, dtype=wp.vec3),
            from_torch(self.frame_body, dtype=wp.vec3),
            from_torch(self.proposal, dtype=wp.vec3),
            self.nv,
        ])
        self.joint.dat.project(
            self.all_snapshot, self.proposal, self.combined,
            pair_counts=self.all_pair_counts,
            positions_out=self.dat_out, refresh_out=self.dat_flags,
            track_moved_from=self.track_from,
        )
        wp.launch(_jinit_post_dat, self.total_verts, inputs=[
            from_torch(self.dat_out, dtype=wp.vec3),
            from_torch(self.frame_body, dtype=wp.vec3),
            from_torch(self.state.candidate, dtype=wp.vec3),
            from_torch(self.body_pos, dtype=wp.vec3),
            self.body_surface_wp, self.dat_flags_wp,
            self.status_wp, self.condition_wp, self.refresh_flag_wp, self.body_dirty_flag_wp,
            self.has_unused, self.nv,
        ])

    def _iteration_eager(self):
        solver = self.solver
        grad = self.energy.gradient(
            self.state.candidate, self.state.inertial, self.state.positions, self.body_contact,
            cloth_pairs=self.cloth_pairs, pair_counts=self.cloth_pair_counts,
            reference=self.cloth_reference,
        )
        if self.pair_stiffness:
            wp.launch(_reset_cross_stats, 1, inputs=[from_torch(self.joint._cross_drift_stats)])
            wp.launch(_pack_and_drift, ((self.total_verts + 255) // 256) * 256, inputs=[
                from_torch(self.state.candidate, dtype=wp.vec3),
                from_torch(self.body_pos, dtype=wp.vec3),
                from_torch(self.reference, dtype=wp.vec3),
                from_torch(self.combined, dtype=wp.vec3),
                from_torch(self.joint._cross_drift_stats),
                self.nv, self.total_verts,
            ])
            cross_contact(
                self.joint, self.state.candidate, self.body_pos, self.pair_stiffness,
                gradient=True, previous=self.previous, radius=self.pair_radius,
                friction=solver.model.material.friction, current=self.combined, out=grad,
                pairs=self.cross_pairs, reference=self.reference,
                fixed_grid=self.cross_fixed_grid, precomputed_drift=True,
            )
        else:
            wp.launch(_jpack_two, self.total_verts, inputs=[
                from_torch(self.state.candidate, dtype=wp.vec3),
                from_torch(self.body_pos, dtype=wp.vec3),
                from_torch(self.combined, dtype=wp.vec3),
                self.nv,
            ])
        update, history = self.network(
            gradient=grad[None], history=self.state.history,
            pinned=solver.model.pinned, graph=solver.graph,
        )
        wp.launch(_jpack_proposal, self.total_verts, inputs=[
            from_torch(self.state.candidate, dtype=wp.vec3),
            from_torch(update[0], dtype=wp.vec3),
            from_torch(self.body_target, dtype=wp.vec3),
            from_torch(self.proposal, dtype=wp.vec3),
            self.nv,
        ])
        self.joint.dat.project(
            self.all_snapshot, self.proposal, self.combined,
            pair_counts=self.all_pair_counts,
            positions_out=self.dat_out, refresh_out=self.dat_flags,
            track_moved_from=self.track_from,
        )
        wp.launch(_jaccept_iter, self.total_verts, inputs=[
            from_torch(self.dat_out, dtype=wp.vec3),
            from_torch(self.state.candidate, dtype=wp.vec3),
            from_torch(self.body_pos, dtype=wp.vec3),
            from_torch(self.body_target, dtype=wp.vec3),
            self.body_surface_wp,
            from_torch(history.last_gradient[0], dtype=wp.vec3),
            from_torch(history.log_scale[0], dtype=wp.vec3),
            from_torch(self.state.history.last_gradient[0], dtype=wp.vec3),
            from_torch(self.state.history.last_update[0], dtype=wp.vec3),
            from_torch(self.state.history.log_scale[0], dtype=wp.vec3),
            self.dat_flags_wp,
            self.has_unused, 1.0e30 if solver.max_log_scale is None else float(solver.max_log_scale), self.nv,
        ])
        wp.launch(_jadvance_flags, 1, inputs=[
            self.dat_flags_wp, self.status_wp, self.condition_wp,
            self.refresh_flag_wp, self.body_dirty_flag_wp, self.interval,
        ])

    def _capture(self, state, control):
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        warp_stream = stream_from_torch(stream)
        self._cap_stream = warp_stream
        with torch.cuda.stream(stream), wp.ScopedStream(warp_stream, sync_enter=False, sync_exit=False):
            self._warmup(state, control)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        self.pool = torch.cuda.MemPool()
        self.graph = torch.cuda.CUDAGraph()
        with (recording(self, self.graph, stream=stream), torch.cuda.use_mem_pool(self.pool),
              wp.ScopedStream(warp_stream, sync_enter=False, sync_exit=False)):
            wp.capture_begin(stream=warp_stream, external=True)
            try:
                wp.capture_if(self.init_flag_wp, self._step_init, stream=warp_stream)
                wp.capture_while(self.condition_wp, self._iteration, stream=warp_stream)
                self._launch_finish()
            finally:
                self.wp_graph = wp.capture_end(stream=warp_stream)
        self._cap_stream = None

    def sync_snapshots_to_joint(self):
        av, ae, cv, ce, xv, xe = self.jcounts.tolist()
        rad = float(self.joint.dat.query_radius)
        ref = self.reference.clone()
        all_p = ContactPairs(
            self.all_pairs.vertex_ids[:av], self.all_pairs.face_ids[:av],
            self.all_pairs.edge_a[:ae], self.all_pairs.edge_b[:ae],
            bucket_ends=self.all_bends.clone(), bucket_radius=rad,
        )
        cloth_p = ContactPairs(
            self.cloth_pairs.vertex_ids[:cv], self.cloth_pairs.face_ids[:cv],
            self.cloth_pairs.edge_a[:ce], self.cloth_pairs.edge_b[:ce],
            bucket_ends=self.cloth_bends.clone(), bucket_radius=rad,
        )
        cross_p = ContactPairs(
            self.cross_pairs.vertex_ids[:xv], self.cross_pairs.face_ids[:xv],
            self.cross_pairs.edge_a[:xe], self.cross_pairs.edge_b[:xe],
            bucket_ends=self.cross_bends.clone(), bucket_radius=rad,
        )
        self.joint.snapshot = ContactSnapshot(ref, all_p)
        self.joint.cloth_snapshot = ContactSnapshot(ref[:self.nv], cloth_p)
        self.joint.cross_pairs = cross_p

    def run_step(self, state: State, control, *, compute_energy: bool) -> tuple[int, int, int, int]:
        if not self.resident:
            self.load_state(state, control, self.jb.positions)
            self.load_snapshots_from_joint()
            self.resident = True
        else:
            targets = [self.body_target, self.control.body_current, self.control.body_next]
            sources = [control.body_next, control.body_current, control.body_next]
            if control.pin_targets is not None and self.control.pin_targets is not None:
                targets.append(self.control.pin_targets)
                sources.append(control.pin_targets)
            torch._foreach_copy_(targets, sources)

        self.status[_J_LIMIT].fill_(self.solver.config.iterations)
        self.status[_J_OVERFLOW].zero_()
        self.status[_J_STEP_DETS].zero_()
        self.init_flag.fill_(1)
        self.finish_flag.fill_(0 if compute_energy else 1)
        self.graph.replay()
        iters, _, overflow, updates, step_dets = self.status.tolist()
        return iters, overflow, updates, step_dets

    def resume_from(self, start_iter: int, body_dirty: bool, *, compute_energy: bool) -> tuple[int, int, int, int]:
        self.load_snapshots_from_joint()
        self.status[_J_ITER].fill_(start_iter)
        self.status[_J_LIMIT].fill_(self.solver.config.iterations)
        self.status[_J_OVERFLOW].zero_()
        self.status[_J_STEP_DETS].zero_()
        self.body_dirty_flag.fill_(1 if body_dirty else 0)
        self.condition.fill_(1 if start_iter < self.solver.config.iterations else 0)
        self.init_flag.zero_()
        self.finish_flag.fill_(0 if compute_energy else 1)
        self.graph.replay()
        iters, _, overflow, updates, step_dets = self.status.tolist()
        return iters, overflow, updates, step_dets


class JointBody:
    """Coupled cloth-and-body stepper using joint DAT to keep fast-moving colliders intersection-free."""

    def __init__(self, solver, body, body_faces, config, targets=None):
        if solver.model.friction_table is not None:
            raise ValueError("JointBody supports one friction per scene, not a friction_table")
        self.solver = solver
        self.config = config
        self.positions = body.clone()
        self.targets = targets
        self.joint = BodyDAT(solver.model, body, body_faces, solver.config, config)
        num_verts = len(solver.model.rest)
        self.body_contact = solver.body_query.allocate_planes(num_verts, body.device)
        num_components = len(solver.body_query.components)
        if num_components == 1:
            prev_face_shape = (num_verts,)
        else:
            prev_face_shape = (num_verts, num_components)
        self.prev_faces = torch.full(prev_face_shape, -1, dtype=torch.int32, device=body.device)
        self.body_max_dist = max(0.01, 4.0 * solver.model.config.body_contact_radius)
        self.metrics = {}
        self._graph: JointIterationGraph | None = None

    def _contact(self, state, frame_body, *, refit=True):
        self.solver.body_query.query_into(
            state.candidate,
            self.positions,
            frame_body,
            self.body_contact,
            max_dist=self.body_max_dist,
            cull_radius=self.body_max_dist,
            prev_faces=self.prev_faces,
            refit=refit,
        )
        state.body_contact = self.body_contact
        if self.targets is not None and (refit or self.solver.energy.targets is None):
            self.solver.energy.targets = self.targets(self.positions)

    def _pressure(self, cloth, previous, *, gradient, current=None, out=None):
        config = self.config
        return cross_contact(
            self.joint,
            cloth,
            self.positions,
            config.pair_contact_stiffness,
            gradient=gradient,
            previous=previous,
            radius=config.pair_contact_radius,
            friction=self.solver.model.material.friction,
            current=current,
            out=out,
        )

    def _can_use_graph(self, state) -> bool:
        return (self.solver.config.cuda_graph
                and state.positions.is_cuda
                and self.joint.can_gpu_partition
                and self.solver.body_query is not None)

    def _step_graph(self, state, control, *, compute_energy: bool):
        solver = self.solver
        if state.previous_velocity is None:
            state.previous_velocity = state.velocity.clone()
        if state.history is None:
            state.history = solver.network.initial_history(state.positions[None])
        if state.candidate is None:
            state.candidate = state.positions.clone()
        if state.inertial is None:
            state.inertial = state.positions.clone()
        if self.joint.snapshot is None:
            self.joint.detect(self.joint.pack(state.positions, self.positions))

        if self._graph is None:
            self._graph = JointIterationGraph(self, state, control)

        g = self._graph
        iters, overflow, updates, step_dets = g.run_step(state, control, compute_energy=compute_energy)
        total_dets = step_dets

        # Rare overflow recovery: grow capacities on host and resume from the exact interrupted iteration.
        while overflow:
            state.candidate.copy_(g.state.candidate)
            state.positions.copy_(g.state.positions)
            state.velocity.copy_(g.state.velocity)
            state.previous_velocity.copy_(g.state.previous_velocity)
            state.inertial.copy_(g.state.inertial)
            state.history.last_gradient.copy_(g.state.history.last_gradient)
            state.history.last_update.copy_(g.state.history.last_update)
            state.history.log_scale.copy_(g.state.history.log_scale)
            self.positions.copy_(g.body_pos)
            frame_body_saved = g.frame_body.clone()
            prev_saved = g.previous.clone()
            body_dirty = bool(g.body_dirty_flag.item())
            self.joint.detect(self.joint.pack(state.candidate, self.positions))
            total_dets += 1
            self._graph = JointIterationGraph(self, state, control)
            g = self._graph
            g.load_state(state, control, self.positions)
            g.frame_body.copy_(frame_body_saved)
            g.previous.copy_(prev_saved)
            g.resident = True
            iters, overflow, updates, dets2 = g.resume_from(iters, body_dirty, compute_energy=compute_energy)
            total_dets += dets2

        self.joint.updates = updates
        self.joint.detections += total_dets
        state.iteration = iters
        self.metrics = {}
        terms = {}

        if compute_energy:
            state.positions.copy_(g.state.positions)
            state.velocity.copy_(g.state.velocity)
            state.previous_velocity.copy_(g.state.previous_velocity)
            state.candidate.copy_(g.state.candidate)
            state.inertial.copy_(g.state.inertial)
            self.positions.copy_(g.body_pos)
            g.sync_snapshots_to_joint()
            state.collision_snapshot = self.joint.cloth_snapshot
            frame_body = g.frame_body
            target = control.body_next
            body_dirty = bool(g.body_dirty_flag.item())
            self._contact(state, frame_body, refit=body_dirty)
            if self.targets is not None and not body_dirty:
                self.solver.energy.targets = self.targets(self.positions)
            error = (self.positions - target).norm(dim=-1)
            self.metrics = {
                "iterations": state.iteration,
                "body_motion_max_mm": float((target - frame_body).norm(dim=-1).max()) * 1000,
                "body_target_rms_mm": float(error.square().mean().sqrt() * 1000),
                "body_target_p99_mm": float(torch.quantile(error, 0.99) * 1000),
                "body_target_max_mm": float(error.max() * 1000),
                "joint_detections": total_dets,
            }
            _, terms = solver.energy.evaluate(
                state.candidate, state.inertial, state.positions,
                state.body_contact, cloth_pairs=state.collision_snapshot.contacts,
            )
            if self.config.pair_contact_stiffness:
                terms["pair_contact"] = self._pressure(state.candidate, g.previous, gradient=False)
            solver.finish(state)
            # Keep graph resident state synchronized with finished state.
            torch._foreach_copy_(
                [g.state.positions, g.state.velocity, g.state.previous_velocity],
                [state.positions, state.velocity, state.previous_velocity],
            )
            return scalar_terms(terms)

        # Fast path: graph already executed _jfinish_step on GPU; mirror positions for callers.
        state.positions.copy_(g.state.positions)
        state.candidate.copy_(g.state.candidate)
        self.positions.copy_(g.body_pos)
        state.frame += 1
        return {}

    @torch.no_grad()
    def step(self, state, control, *, compute_energy=True):
        if self._can_use_graph(state):
            return self._step_graph(state, control, compute_energy=compute_energy)

        solver = self.solver
        frame_body = self.positions.clone()
        target = control.body_next
        detections = self.joint.detections
        if self.config.pair_contact_stiffness:
            previous = torch.cat((state.positions, frame_body))
        else:
            previous = None

        if state.previous_velocity is None:
            state.previous_velocity = state.velocity.clone()
        state.inertial, init_target = solver.predict(state, control)
        state.candidate, self.positions = self.joint.project(state.positions, frame_body, init_target, frame_body)
        state.collision_snapshot = self.joint.cloth_snapshot
        state.iteration = 0
        if state.history is None:
            state.history = solver.network.initial_history(state.positions[None])

        network = solver.inference_network()
        body_dirty = True
        for _ in range(solver.config.iterations):
            self._contact(state, frame_body, refit=body_dirty)
            inputs = solver.network_inputs(state, state.candidate)
            candidate = state.candidate
            combined = None
            if self.config.pair_contact_stiffness:
                combined = self.joint.pack(candidate, self.positions)
                self._pressure(candidate, previous, gradient=True, current=combined, out=inputs["gradient"][0])
            update, history = network(**inputs)
            state.candidate, self.positions = self.joint.project(
                candidate, self.positions, candidate + update[0], target, current=combined,
            )
            body_dirty = self.joint.last_body_moved
            state.collision_snapshot = self.joint.cloth_snapshot
            state.history = History(
                history.last_gradient,
                (state.candidate - candidate)[None],
                solver.clamp_log_scale(history.log_scale),
            )
            state.iteration += 1

        self.metrics = {}
        terms = {}
        if compute_energy:
            self._contact(state, frame_body, refit=body_dirty)
            error = (self.positions - target).norm(dim=-1)
            self.metrics = {
                "iterations": state.iteration,
                "body_motion_max_mm": float((target - frame_body).norm(dim=-1).max()) * 1000,
                "body_target_rms_mm": float(error.square().mean().sqrt() * 1000),
                "body_target_p99_mm": float(torch.quantile(error, 0.99) * 1000),
                "body_target_max_mm": float(error.max() * 1000),
                "joint_detections": self.joint.detections - detections,
            }
            _, terms = solver.energy.evaluate(
                state.candidate, state.inertial, state.positions,
                state.body_contact, cloth_pairs=state.collision_snapshot.contacts,
            )
            if self.config.pair_contact_stiffness:
                terms["pair_contact"] = self._pressure(state.candidate, previous, gradient=False)
        solver.finish(state)
        return scalar_terms(terms) if compute_energy else {}
