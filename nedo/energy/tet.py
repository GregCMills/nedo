"""Stable Neo-Hookean tetrahedral elasticity wrapped around the base physical energy."""
import torch
import warp as wp

from ..warp_utils import KernelLauncher, from_torch, warp_stream
from ..sums import Forces, add_force, summed, total

wp.set_module_options({"enable_backward": False})


@wp.func
def _tet_kinematics(x: wp.array[wp.vec3], tets: wp.array2d[wp.int32], dm: wp.mat33, t: int):
    i, j, k, l = tets[t, 0], tets[t, 1], tets[t, 2], tets[t, 3]
    f = wp.matrix_from_cols(x[j] - x[i], x[k] - x[i], x[l] - x[i]) * dm
    f0 = wp.vec3(f[0, 0], f[1, 0], f[2, 0])
    f1 = wp.vec3(f[0, 1], f[1, 1], f[2, 1])
    f2 = wp.vec3(f[0, 2], f[1, 2], f[2, 2])
    c0, c1, c2 = wp.cross(f1, f2), wp.cross(f2, f0), wp.cross(f0, f1)
    return i, j, k, l, f0, f1, f2, c0, c1, c2


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _tet_energy(
    x: wp.array[wp.vec3],
    tets: wp.array2d[wp.int32],
    dm_inverse: wp.array[wp.mat33],
    volume: wp.array[float],
    mu: float,
    lam: float,
    values: wp.array[float],
):
    t = wp.tid()
    _i, _j, _k, _l, f0, f1, f2, c0, _c1, _c2 = _tet_kinematics(x, tets, dm_inverse[t], t)
    stretch = wp.dot(f0, c0) - 1.0 - mu / lam
    invariant = wp.dot(f0, f0) + wp.dot(f1, f1) + wp.dot(f2, f2)
    values[t] = volume[t] * (0.5 * mu * (invariant - 3.0) + 0.5 * lam * stretch * stretch - 0.5 * mu * mu / lam)


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _tet_gradient(
    x: wp.array[wp.vec3],
    tets: wp.array2d[wp.int32],
    dm_inverse: wp.array[wp.mat33],
    volume: wp.array[float],
    mu: float,
    lam: float,
    forces: Forces,
):
    t = wp.tid()
    if tets[t, 0] == tets[t, 1]:  # spare room (solver/room.py)
        return
    dm = dm_inverse[t]
    i, j, k, l, f0, f1, f2, c0, c1, c2 = _tet_kinematics(x, tets, dm, t)
    pressure = lam * (wp.dot(f0, c0) - 1.0 - mu / lam)
    stress = wp.matrix_from_cols(mu * f0 + pressure * c0, mu * f1 + pressure * c1, mu * f2 + pressure * c2)
    h = volume[t] * stress * wp.transpose(dm)
    gj = wp.vec3(h[0, 0], h[1, 0], h[2, 0])
    gk = wp.vec3(h[0, 1], h[1, 1], h[2, 1])
    gl = wp.vec3(h[0, 2], h[1, 2], h[2, 2])
    add_force(forces, i, -gj - gk - gl)
    add_force(forces, j, gj)
    add_force(forces, k, gk)
    add_force(forces, l, gl)


# The same law with a mu and a lambda for each cell, already multiplied by its volume: one read
# per cell, as above. (J - 1 - mu / lambda) is multiplied out, which saves the division.
@wp.kernel(module="unique", module_options={"enable_backward": False})
def _cell_energy(
    x: wp.array[wp.vec3],
    tets: wp.array2d[wp.int32],
    dm_inverse: wp.array[wp.mat33],
    stiffness: wp.array[wp.vec2],
    values: wp.array[float],
):
    t = wp.tid()
    _i, _j, _k, _l, f0, f1, f2, c0, _c1, _c2 = _tet_kinematics(x, tets, dm_inverse[t], t)
    mu, lam = stiffness[t][0], stiffness[t][1]
    growth = wp.dot(f0, c0) - 1.0
    invariant = wp.dot(f0, f0) + wp.dot(f1, f1) + wp.dot(f2, f2)
    values[t] = mu * (0.5 * (invariant - 3.0) - growth) + 0.5 * lam * growth * growth


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _cell_gradient(
    x: wp.array[wp.vec3],
    tets: wp.array2d[wp.int32],
    dm_inverse: wp.array[wp.mat33],
    stiffness: wp.array[wp.vec2],
    forces: Forces,
):
    t = wp.tid()
    if tets[t, 0] == tets[t, 1]:
        return
    dm = dm_inverse[t]
    i, j, k, l, f0, f1, f2, c0, c1, c2 = _tet_kinematics(x, tets, dm, t)
    mu, lam = stiffness[t][0], stiffness[t][1]
    pressure = lam * (wp.dot(f0, c0) - 1.0) - mu
    h = wp.matrix_from_cols(mu * f0 + pressure * c0, mu * f1 + pressure * c1, mu * f2 + pressure * c2) * wp.transpose(dm)
    gj = wp.vec3(h[0, 0], h[1, 0], h[2, 0])
    gk = wp.vec3(h[0, 1], h[1, 1], h[2, 1])
    gl = wp.vec3(h[0, 2], h[1, 2], h[2, 2])
    add_force(forces, i, -gj - gk - gl)
    add_force(forces, j, gj)
    add_force(forces, k, gk)
    add_force(forces, l, gl)


class TetEnergy:
    """Add Stable Neo-Hookean tetrahedral elasticity to the base physical objective."""

    def __init__(self, base):
        wp.init()
        model = base.model
        self.base = base
        self.model = model
        self.mu, self.lam = model.tet_material.lame
        self.launcher = KernelLauncher()
        self._tets_i32 = model.tets.to(torch.int32).contiguous()
        self._dm_inv = model.tet_dm_inverse.contiguous()
        if model.tet_stiffness_scale is not None:
            self._volume = (model.tet_volume * model.tet_stiffness_scale).contiguous()
        else:
            self._volume = model.tet_volume.contiguous()
        self._tets_wp = from_torch(self._tets_i32)
        self._dm_inv_wp = from_torch(self._dm_inv, dtype=wp.mat33)
        self._volume_wp = from_torch(self._volume)
        self._energy, self._gradient = _tet_energy, _tet_gradient
        self._elastic = [self._volume_wp, self.mu, self.lam]  # what the kernels take besides the shape
        if model.tet_lame is not None:
            self._stiffness = (model.tet_lame * self._volume[:, None]).contiguous()
            self._energy, self._gradient = _cell_energy, _cell_gradient
            self._elastic = [from_torch(self._stiffness, dtype=wp.vec2)]
            self._held = self._stiffness  # how the cells resist a rigid body that they hang on (solver/hung.py)
            if model.tet_bulk is not None:
                self._held = self._stiffness.clone()
                self._held[:, 1] += model.tet_bulk * self._volume

    @torch.no_grad()
    def evaluate(self, candidate, *args, **kwargs):
        value, terms = self.base.evaluate(candidate, *args, **kwargs)
        values = candidate.new_empty(len(self._tets_i32))
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            self.launcher.launch(
                self._energy,
                len(self._tets_i32),
                inputs=[
                    (candidate, wp.vec3), self._tets_wp, self._dm_inv_wp, *self._elastic, values,
                ],
            )
        elastic = values.sum()
        terms["tet_elasticity"] = elastic
        return value + elastic, terms

    @torch.no_grad()
    @summed
    def gradient(self, candidate, *args, **kwargs):
        gradient = self.base.gradient(candidate, *args, **kwargs)
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            self.launcher.launch(
                self._gradient,
                len(self._tets_i32),
                inputs=[
                    (candidate, wp.vec3), self._tets_wp, self._dm_inv_wp, *self._elastic, total(),
                ],
            )
        return gradient
