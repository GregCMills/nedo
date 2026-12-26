import torch
from torch.autograd.function import once_differentiable
import warp as wp

from ..config import SolverConfig
from ..warp_utils import KernelLauncher, from_torch, pair_threads, warp_stream
from .kernels import (
    EnergyTrajectory,
    FrictionTable,
    build_primitive_boxes,
    contact_gradient,
    elasticity_gradient,
    physical_energy,
    physical_values,
    vertex_gradient,
    weighted_gradients,
)
from ..sums import summed, total


TERM_NAMES = (
    "inertia",
    "stretching",
    "bending",
    "gravity",
    "body_contact",
    "body_friction",
    "cloth_contact",
    "cloth_friction",
)


def scalar_terms(terms):
    return dict(zip(terms, torch.stack(tuple(terms.values())).tolist()))


def _stretching_coefficients(material):
    return _membrane_coefficients(material.tri_ke, material.tri_ka)


def _membrane_coefficients(ke, ka):
    # Derivative d(density)/d(det) evaluated at det = 1e-20 (J = 1e-10) for C^1 extension.
    bulk = ka + ke
    slope = (bulk * (1e-10 - 1) - ke) / 2e-10
    return bulk, slope


def _own_moduli(model):
    """Each face's own mu, bulk and slope, [F, 3]. Empty: the material's."""
    if model.face_moduli is None:
        return model.rest.new_empty((0, 3))
    if model.face_moduli.shape != (len(model.faces), 2):
        raise ValueError("face_moduli: expected tri_ke and tri_ka for every face")
    ke, ka = model.face_moduli.double().unbind(1)
    return torch.stack((ke, *_membrane_coefficients(ke, ka)), 1).to(model.rest).contiguous()


def set_trajectory_state(trajectory, candidate, inertial, current, values, gradients, summed_gradient=None):
    trajectory.x = from_torch(candidate, dtype=wp.vec3)
    trajectory.inertial = from_torch(inertial, dtype=wp.vec3)
    trajectory.current = from_torch(current, dtype=wp.vec3)
    trajectory.values = from_torch(values)
    trajectory.gradients = from_torch(gradients, dtype=wp.vec3)
    if summed_gradient is not None:
        trajectory.summed_gradient = from_torch(summed_gradient, dtype=wp.vec3)


class EnergyTerms(torch.autograd.Function):
    @staticmethod
    def forward(ctx, candidate, values, gradients, node_ids):
        ctx.save_for_backward(gradients, node_ids)
        return values

    @staticmethod
    @once_differentiable
    def backward(ctx, weights):
        gradients, node_ids = ctx.saved_tensors
        result = gradients.new_empty(gradients.shape[1:])
        if node_ids is None:
            node_ids = result.new_empty(0, dtype=torch.int64)
        weights = weights.reshape(-1, gradients.shape[0])
        with wp.ScopedStream(warp_stream(result.device), sync_enter=False, sync_exit=False):
            wp.launch(
                weighted_gradients,
                len(result),
                inputs=[
                    from_torch(gradients, dtype=wp.vec3),
                    from_torch(weights),
                    from_torch(node_ids),
                    from_torch(result, dtype=wp.vec3),
                ],
            )
        return result, None, None, None


class Energy:
    """Physical incremental potential and analytical gradients."""

    def __init__(self, model, solver_config: SolverConfig | None = None):
        wp.init()
        self.model = model
        self.solver_config = solver_config or SolverConfig()
        self.launcher = KernelLauncher()
        sm_count = wp.get_device(str(model.rest.device)).sm_count
        self.bins = max(len(model.rest), len(model.faces), len(model.bending_indices))
        self.contact_launch_size = pair_threads(sm_count, len(model.rest))
        if sm_count == 0:  # the CPU reports 0 SMs, which made the contact gradient launch empty
            self.contact_launch_size = 1 << 30
        self.has_cloth_elasticity = model.tets is None
        self.has_hung_skin = False  # whether faces that count for elasticity can have corners on rigid bodies (solver/hung_skin.py)

        dev = model.rest.device
        self._empty_grad_table = model.rest.new_empty((0, 0, 3))
        self._empty_grad_1d = from_torch(model.rest.new_empty((0, 3)), dtype=wp.vec3)
        self._empty_planes = from_torch(self._empty_grad_table, dtype=wp.vec3)
        self._empty_indices = from_torch(model.faces.new_empty(0, dtype=torch.int32))
        self._empty_counts = from_torch(model.faces.new_empty(0, dtype=torch.int32))
        self._empty_hx = from_torch(torch.empty(0, dtype=torch.int32, device=dev))
        self._empty_hyz = from_torch(torch.empty((0, 2), dtype=torch.int32, device=dev), dtype=wp.vec2i)
        self._drift_stats = torch.tensor(
            [0, 0, 0x7F800000, 0x7F800000, 0x7F800000, -0x7F800001, -0x7F800001, -0x7F800001, 0, 0, 0, 0],
            dtype=torch.int32, device=dev,
        )
        self._drift_stats_wp = from_torch(self._drift_stats)
        self._vert_hx = torch.empty(len(model.rest), dtype=torch.int32, device=dev)
        self._vert_hyz = torch.empty((len(model.rest), 2), dtype=torch.int32, device=dev)
        self._face_hx = torch.empty(len(model.faces), dtype=torch.int32, device=dev)
        self._face_hyz = torch.empty((len(model.faces), 2), dtype=torch.int32, device=dev)
        self._edge_hx = torch.empty(len(model.edges), dtype=torch.int32, device=dev)
        self._edge_hyz = torch.empty((len(model.edges), 2), dtype=torch.int32, device=dev)
        self._vert_hx_wp = from_torch(self._vert_hx)
        self._vert_hyz_wp = from_torch(self._vert_hyz, dtype=wp.vec2i)
        self._face_hx_wp = from_torch(self._face_hx)
        self._face_hyz_wp = from_torch(self._face_hyz, dtype=wp.vec2i)
        self._edge_hx_wp = from_torch(self._edge_hx)
        self._edge_hyz_wp = from_torch(self._edge_hyz, dtype=wp.vec2i)

        # Keep backing int32 tensors alive for static Warp array views.
        self._static_tensors = self._statics(model)
        *shape, own = self._static_tensors
        self.static = [from_torch(tensor) for tensor in shape]
        self.own_wp = from_torch(own, dtype=wp.vec3)
        self.friction_table = FrictionTable()
        self._friction_tensors = None
        if model.friction_table is not None:
            self._bind_friction()

    @staticmethod
    def _statics(model):
        return (
            model.vertex_mass,
            model.faces.int().contiguous(),
            model.dm_inverse,
            model.face_area,
            model.bending_indices.int().contiguous(),
            model.bending_weight,
            model.edges.int().contiguous(),
            _own_moduli(model),
        )

    @torch.no_grad()
    def load(self, model):
        """Take the arrays of another model of the same sizes. Captured graphs follow."""
        for mine, other in zip(self._static_tensors, self._statics(model)):
            mine.copy_(other)
        if self._friction_tensors is not None:
            self._friction_tensors[0].copy_(model.friction_table)
            self._friction_tensors[1].copy_(model.friction_ids)

    def _bind_friction(self):
        model = self.model
        pairs, ids = model.friction_table, model.friction_ids
        if pairs.ndim != 2 or pairs.shape[0] != pairs.shape[1] or not torch.equal(pairs, pairs.T) or (pairs < 0).any():
            raise ValueError("friction_table must be square, symmetric and nonnegative")
        if ids is None or ids.shape != (len(model.rest),) or ids.min() < 0 or ids.max() >= len(pairs):
            raise ValueError("friction_ids must give each vertex a row of friction_table")
        # Own copies: captured graphs keep their addresses, and set_friction writes into them.
        self._friction_tensors = [pairs.to(torch.float32).clone().contiguous(),
                                  ids.to(torch.int32).clone().contiguous(), None]
        self.friction_table.pairs = from_torch(self._friction_tensors[0])
        self.friction_table.ids = from_torch(self._friction_tensors[1])

    def set_obstacles(self, components):
        """Look up the material of each connected component of the obstacle mesh."""
        if self._friction_tensors is None:
            return
        ids = self.model.obstacle_friction_ids
        if ids is None or ids.min() < 0 or ids.max() >= len(self._friction_tensors[0]):
            raise ValueError("obstacle_friction_ids must give each obstacle vertex a row of friction_table")
        # Any vertex of its own.
        first = torch.stack([part.min().long() for part in components])
        self._friction_tensors[2] = ids[first].to(torch.int32).contiguous()
        self.friction_table.obstacles = from_torch(self._friction_tensors[2])

    @torch.no_grad()
    def set_friction(self, pairs):
        """New values for the friction table, from the next step on. Captured graphs stay valid."""
        if self._friction_tensors is None:
            raise ValueError("This model was built without a friction_table")
        self._friction_tensors[0].copy_(torch.as_tensor(pairs))

    def _body_arrays(self, contact):
        if contact is None:
            return [self._empty_planes, self._empty_planes, self._empty_planes]
        return [
            from_torch(contact.collision_points, dtype=wp.vec3),
            from_torch(contact.collision_displacement, dtype=wp.vec3),
            from_torch(contact.collision_normals, dtype=wp.vec3),
        ]

    def _pair_arrays(self, pairs):
        if pairs is None:
            return [self._empty_indices] * 4
        return [
            from_torch(pairs.vertex_ids),
            from_torch(pairs.face_ids),
            from_torch(pairs.edge_a),
            from_torch(pairs.edge_b),
        ]

    def build_trajectory(self, contact, pairs, body_stiffness, cloth_stiffness) -> EnergyTrajectory:
        config = self.model.config
        material = self.model.material
        traj = EnergyTrajectory()
        traj.mass, traj.faces, traj.dm, traj.area, traj.hinges, traj.bending_weight, traj.edges = self.static
        traj.points, traj.body_displacement, traj.normals = self._body_arrays(contact)
        traj.vertices, traj.face_ids, traj.first_edges, traj.second_edges = self._pair_arrays(pairs)
        traj.summed_gradient = self._empty_grad_1d
        traj.dt = config.dt
        traj.epsilon = config.friction_eps * config.dt
        traj.gravity = config.gravity
        traj.mu = material.tri_ke
        traj.bulk, traj.slope = _stretching_coefficients(material)
        traj.own = self.own_wp
        traj.body_radius = config.body_contact_radius
        traj.cloth_radius = config.cloth_contact_radius
        traj.body_k = config.body_contact_stiffness if body_stiffness is None else body_stiffness
        traj.cloth_k = config.cloth_contact_stiffness if cloth_stiffness is None else cloth_stiffness
        traj.body_friction = material.friction
        traj.cloth_friction = material.friction if material.cloth_friction is None else material.cloth_friction
        traj.friction_table = self.friction_table
        traj.edge_epsilon = self.solver_config.edge_eps
        pair_count = len(traj.vertices) + len(traj.first_edges) if traj.cloth_k else 0
        traj.count = max(self.bins, pair_count)
        return traj

    @torch.no_grad()
    def _evaluate(self, candidate, inertial, current, body_contact=None,
                  *, cloth_pairs, cloth_stiffness=None, body_stiffness=None,
                  compute_gradients=True):
        traj = self.build_trajectory(body_contact, cloth_pairs, body_stiffness, cloth_stiffness)
        values = candidate.new_zeros((8, self.bins))
        if compute_gradients:
            gradients = candidate.new_zeros((8, len(candidate), 3))
        else:
            gradients = self._empty_grad_table
        set_trajectory_state(traj, candidate, inertial, current, values, gradients)
        kernel = physical_energy if compute_gradients else physical_values
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            self.launcher.launch(kernel, traj.count, [traj], device=str(candidate.device))
        return values.sum(1), gradients

    def evaluate(self, candidate, *args, **kwargs):
        differentiate = torch.is_grad_enabled() and candidate.requires_grad
        values, gradients = self._evaluate(candidate, *args, compute_gradients=differentiate, **kwargs)
        if differentiate:
            values = EnergyTerms.apply(candidate, values, gradients, None)
        return values.sum(), dict(zip(TERM_NAMES, values.unbind()))

    @torch.no_grad()
    @summed
    def gradient(self, candidate, inertial, current, body_contact=None,
                 *, cloth_pairs, cloth_stiffness=None, body_stiffness=None,
                 pair_counts=None, reference=None):
        model = self.model
        config = model.config
        material = model.material
        body_k = config.body_contact_stiffness if body_stiffness is None else body_stiffness
        cloth_k = config.cloth_contact_stiffness if cloth_stiffness is None else cloth_stiffness
        if material.cloth_friction is None:
            cloth_friction = material.friction
        else:
            cloth_friction = material.cloth_friction

        gradient = torch.empty_like(candidate)
        mass, faces, dm, area, hinges, bending_weight, edges = self.static
        x = (candidate, wp.vec3)
        inertia = (inertial, wp.vec3)
        previous = (current, wp.vec3)
        grad_arg = (gradient, wp.vec3)
        if body_contact is None:
            body = [self._empty_planes, self._empty_planes, self._empty_planes]
        else:
            body = [
                (body_contact.collision_points, wp.vec3),
                (body_contact.collision_displacement, wp.vec3),
                (body_contact.collision_normals, wp.vec3),
            ]
        epsilon = config.friction_eps * config.dt
        bulk, slope = _stretching_coefficients(material)

        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            self.launcher.launch(
                vertex_gradient,
                len(candidate),
                inputs=[
                    x, inertia, previous, mass, config.dt, config.gravity,
                    *body, config.body_contact_radius, body_k, material.friction, self.friction_table, epsilon,
                    grad_arg, self._drift_stats_wp,
                ],
            )
            elastic_count = max(len(model.faces), len(model.bending_indices)) if self.has_cloth_elasticity else 0
            if elastic_count:
                self.launcher.launch(
                    elasticity_gradient,
                    elastic_count,
                    inputs=[x, faces, dm, area, hinges, bending_weight, material.tri_ke, bulk, slope,
                            self.own_wp, total()],
                )
            if cloth_pairs is not None and cloth_k != 0.0:
                counts = self._empty_counts if pair_counts is None else pair_counts
                vt_cap = len(cloth_pairs.vertex_ids)
                ee_cap = len(cloth_pairs.edge_a)
                use_buckets = (
                    cloth_pairs.bucket_ends is not None
                    and cloth_pairs.bucket_radius > 0.0
                    and reference is not None
                    and len(reference) == len(candidate)
                )
                ref_arg = (reference, wp.vec3) if use_buckets else self._empty_grad_1d
                b_ends = cloth_pairs.bucket_ends if use_buckets else self._empty_counts
                b_rad = float(cloth_pairs.bucket_radius) if use_buckets else 0.0
                if vt_cap or ee_cap:
                    vhx_wp = self._vert_hx_wp if vt_cap else self._empty_hx
                    vhyz_wp = self._vert_hyz_wp if vt_cap else self._empty_hyz
                    fhx_wp = self._face_hx_wp if vt_cap else self._empty_hx
                    fhyz_wp = self._face_hyz_wp if vt_cap else self._empty_hyz
                    ehx_wp = self._edge_hx_wp if ee_cap else self._empty_hx
                    ehyz_wp = self._edge_hyz_wp if ee_cap else self._empty_hyz
                    prim_raw = max(
                        len(candidate) if (use_buckets or vt_cap) else 0,
                        len(model.faces) if vt_cap else 0,
                        len(model.edges) if ee_cap else 0,
                    )
                    prim_dim = ((prim_raw + 255) // 256) * 256
                    self.launcher.launch(
                        build_primitive_boxes,
                        prim_dim,
                        inputs=[
                            x, ref_arg, faces, edges,
                            vhx_wp, vhyz_wp, fhx_wp, fhyz_wp, ehx_wp, ehyz_wp,
                            config.cloth_contact_radius, self._drift_stats_wp,
                        ],
                    )
                if vt_cap or ee_cap:
                    stride = min(max(vt_cap, ee_cap), self.contact_launch_size)
                    self.launcher.launch(
                        contact_gradient,
                        stride,
                        inputs=[
                            x, previous, faces, edges, vhx_wp, vhyz_wp, fhx_wp, fhyz_wp, ehx_wp, ehyz_wp,
                            cloth_pairs.vertex_ids, cloth_pairs.face_ids, cloth_pairs.edge_a, cloth_pairs.edge_b,
                            config.cloth_contact_radius, cloth_k, cloth_friction, self.friction_table, epsilon,
                            self.solver_config.edge_eps, counts, self._drift_stats_wp, b_ends, b_rad,
                            stride, total(),
                        ],
                    )
        return gradient
