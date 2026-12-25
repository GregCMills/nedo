from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .collision.topology import contact_filter_keys, mesh_topology, stitch_contact_filter_keys
from .config import Material, PhysicsConfig, TetMaterial
from .sums import add_once


@dataclass
class Model:
    rest: torch.Tensor
    faces: torch.Tensor
    edges: torch.Tensor
    bending_indices: torch.Tensor
    bending_weight: torch.Tensor
    dm_inverse: torch.Tensor
    face_area: torch.Tensor
    vertex_mass: torch.Tensor
    rest_edge_length: torch.Tensor
    pinned: torch.Tensor
    vertex_triangle_filter: torch.Tensor
    edge_edge_filter: torch.Tensor
    material: Material
    config: PhysicsConfig
    # Stiffness of the cloth by face, in place of the material's one pair: tri_ke and tri_ka in N/m.
    # Bending has its own value per hinge as it is, in bending_weight. [F, 2]
    face_moduli: torch.Tensor | None = None
    tets: torch.Tensor | None = None
    tet_dm_inverse: torch.Tensor | None = None
    tet_volume: torch.Tensor | None = None
    tet_stiffness_scale: torch.Tensor | None = None
    # Elasticity by cell, in place of the material's one pair: mu and lambda in Pa, as from
    # TetMaterial.lame. [T, 2]
    tet_lame: torch.Tensor | None = None
    tet_material: TetMaterial | None = None
    # How strongly each cell resists the rate at which it changes shape, Pa s (solver/loss.py). None: nothing does. [T]
    tet_viscosity: torch.Tensor | None = None
    # What an energy term around the solver's own adds to each cell's resistance to a change of volume, Pa, for the bodies on
    # which cells hang (solver/hung.py). None: nothing does. [T]
    tet_bulk: torch.Tensor | None = None
    face_tet_ids: torch.Tensor | None = None
    graph_edges: torch.Tensor | None = None
    # Friction by material, in place of the material's two values: friction_table[a, b] between
    # materials a and b, and which material each vertex and each obstacle vertex is.
    friction_table: torch.Tensor | None = None
    friction_ids: torch.Tensor | None = None
    obstacle_friction_ids: torch.Tensor | None = None
    ties: torch.Tensor | None = None  # a vertex of one object and four of another: held together by a force from outside

    def has_cloth(self) -> torch.Tensor:
        """Whether there is cloth: a face with a point that can move and belongs to no solid. What only moves as
        it is told, such as a blade, or as a hard body has all its points pinned, and so has spare room
        (solver/room.py). A tensor, so that nobody need wait for the GPU."""
        loose = ~self.pinned
        if self.tets is not None:
            loose.index_fill_(0, self.tets.flatten(), False)
        return loose[self.faces].any()

    def edge_ratios(self, positions: torch.Tensor) -> torch.Tensor:
        start, end = self.edges.T
        return (positions[..., end, :] - positions[..., start, :]).norm(dim=-1) / self.rest_edge_length


class ModelBuilder:
    """Precompute cloth rest geometry, topology, and collision filters for reusable Model builds."""

    def __init__(self, rest, faces, *, pinned=None, stitches=None):
        self.rest = rest
        self.faces = faces
        self.pinned = pinned
        has_stitches = stitches is not None and stitches[0].numel() > 0
        self._stitches = tuple(t.detach().clone() for t in stitches) if has_stitches else None
        self._geometry = None
        self._filters = {}

    def build(self, material=None, config=None, *, filter_rings: int = 2) -> Model:
        material = material or Material()
        config = config or PhysicsConfig()
        if self._geometry is None:
            self._geometry = self._build_geometry()
        geometry, vertex_area, hinge_length = self._geometry
        if filter_rings not in self._filters:
            mesh = (geometry["faces"], geometry["edges"], len(geometry["rest"]), filter_rings)
            if self._stitches is None:
                self._filters[filter_rings] = contact_filter_keys(*mesh)
            else:
                self._filters[filter_rings] = stitch_contact_filter_keys(*mesh, *self._stitches)
        vt_filter, ee_filter = self._filters[filter_rings]
        return Model(
            **geometry,
            vertex_mass=vertex_area * material.density,
            bending_weight=material.edge_ke * hinge_length,
            vertex_triangle_filter=vt_filter,
            edge_edge_filter=ee_filter,
            material=material,
            config=config,
        )

    def _build_geometry(self):
        rest = self.rest.detach().clone()
        faces = self.faces.to(device=rest.device, dtype=torch.long).clone()
        triangles = rest[faces]
        first = triangles[:, 1] - triangles[:, 0]
        second = triangles[:, 2] - triangles[:, 0]
        cross = torch.cross(first, second, dim=-1)
        area = 0.5 * cross.norm(dim=-1)
        if (area <= 1e-12).any():
            raise ValueError("rest triangles must have positive area")

        basis0 = F.normalize(first, dim=-1)
        basis1 = F.normalize(torch.cross(F.normalize(cross, dim=-1), basis0, dim=-1), dim=-1)
        dm = torch.stack((basis0, basis1), dim=-2) @ torch.stack((first, second), dim=-1)

        vertex_area = rest.new_zeros(len(rest))
        for corner in range(3):
            add_once(vertex_area, faces[:, corner], area / 3)

        edges, face_pairs, shared_edges = mesh_topology(faces)
        hinge_faces = faces[face_pairs]
        opposite = hinge_faces[
            (hinge_faces != shared_edges[:, None, :1]) & (hinge_faces != shared_edges[:, None, 1:])
        ].reshape(-1, 2)
        bending_indices = torch.cat((opposite, shared_edges), dim=-1)
        hinge_length = (rest[shared_edges[:, 1]] - rest[shared_edges[:, 0]]).norm(dim=-1)

        if self.pinned is None:
            pinned = torch.zeros(len(rest), dtype=torch.bool, device=rest.device)
        else:
            pinned = self.pinned.to(device=rest.device, dtype=torch.bool).clone()

        geometry = {
            "rest": rest,
            "faces": faces,
            "edges": edges,
            "bending_indices": bending_indices,
            "dm_inverse": torch.linalg.inv(dm),
            "face_area": area,
            "rest_edge_length": (rest[edges[:, 1]] - rest[edges[:, 0]]).norm(dim=-1),
            "pinned": pinned,
        }
        return geometry, vertex_area, hinge_length


def _unique_edges(cells: torch.Tensor) -> torch.Tensor:
    n = cells.shape[1]
    pairs = torch.cat([cells[:, [i, j]] for i in range(n) for j in range(i + 1, n)])
    return pairs.sort(dim=1).values.unique(dim=0)


class TetModelBuilder:
    """Precompute tetrahedral rest geometry, surface topology, and collision filters."""

    def __init__(self, rest, tets, *, pinned=None, tet_density=None, tet_stiffness_scale=None,
                 tet_lame=None):
        self.rest = rest
        self.tets = tets
        self.pinned = pinned
        self.tet_density = tet_density
        self.tet_stiffness_scale = tet_stiffness_scale
        self.tet_lame = tet_lame
        self._geometry = None
        self._filters = {}

    def build(self, material=None, config=None, *, filter_rings: int = 2) -> Model:
        material = material or TetMaterial()
        config = config or PhysicsConfig()
        if self._geometry is None:
            self._geometry = self._build_geometry()
        geometry, vertex_volume = self._geometry
        if filter_rings not in self._filters:
            self._filters[filter_rings] = contact_filter_keys(
                geometry["faces"], geometry["edges"], len(geometry["rest"]), filter_rings,
            )
        vt_filter, ee_filter = self._filters[filter_rings]
        cloth_material = Material(friction=material.friction, cloth_friction=material.cloth_friction)
        if self.tet_density is not None:
            density = self.tet_density.to(device=geometry["rest"].device, dtype=geometry["rest"].dtype)
            vertex_mass = geometry["rest"].new_zeros(len(geometry["rest"]))
            tet_mass = geometry["tet_volume"] * density / 4.0
            for corner in range(4):
                add_once(vertex_mass, geometry["tets"][:, corner], tet_mass)
        else:
            vertex_mass = vertex_volume * material.density
        stiffness_scale = None
        if self.tet_stiffness_scale is not None:
            stiffness_scale = self.tet_stiffness_scale.to(
                device=geometry["rest"].device, dtype=geometry["rest"].dtype,
            ).contiguous()
        lame = None
        if self.tet_lame is not None:
            if self.tet_lame.shape != (len(geometry["tets"]), 2):
                raise ValueError("tet_lame: expected mu and lambda for every tetrahedron")
            lame = self.tet_lame.to(device=geometry["rest"].device, dtype=geometry["rest"].dtype).contiguous()
        return Model(
            **geometry,
            vertex_mass=vertex_mass,
            vertex_triangle_filter=vt_filter,
            edge_edge_filter=ee_filter,
            material=cloth_material,
            config=config,
            tet_stiffness_scale=stiffness_scale,
            tet_lame=lame,
            tet_material=material,
        )

    def _build_geometry(self):
        rest = self.rest.detach().clone()
        tets = self.tets.to(device=rest.device, dtype=torch.long).clone()
        corners = rest[tets]
        dm = (corners[:, 1:] - corners[:, :1]).transpose(1, 2)
        volume = torch.linalg.det(dm.double()).to(rest.dtype) / 6.0
        if (volume <= 0).any():
            raise ValueError("rest tetrahedra must have positive volume")

        vertex_volume = rest.new_zeros(len(rest))
        for corner in range(4):
            add_once(vertex_volume, tets[:, corner], volume / 4.0)
        if (vertex_volume <= 0).any():
            raise ValueError("every vertex must belong to a tetrahedron")

        # Boundary triangles belong to a single tetrahedron; winding points outward.
        faces = tets[:, [[0, 2, 1], [0, 3, 2], [0, 1, 3], [1, 2, 3]]].reshape(-1, 3)
        _, inverse, counts = faces.sort(dim=1).values.unique(dim=0, return_inverse=True, return_counts=True)
        boundary = counts[inverse] == 1
        faces = faces[boundary]
        face_tet_ids = torch.arange(len(tets), device=rest.device).repeat_interleave(4)[boundary]
        edges = _unique_edges(faces)
        graph_edges = _unique_edges(tets)

        if self.pinned is None:
            pinned = torch.zeros(len(rest), dtype=torch.bool, device=rest.device)
        else:
            pinned = self.pinned.to(device=rest.device, dtype=torch.bool).clone()

        geometry = {
            "rest": rest,
            "faces": faces,
            "edges": edges,
            "bending_indices": tets.new_empty((0, 4)),
            "bending_weight": rest.new_empty(0),
            "dm_inverse": torch.eye(2, dtype=rest.dtype, device=rest.device).expand(len(faces), 2, 2).contiguous(),
            "face_area": rest.new_zeros(len(faces)),
            "rest_edge_length": (rest[edges[:, 1]] - rest[edges[:, 0]]).norm(dim=-1),
            "pinned": pinned,
            "tets": tets,
            "tet_dm_inverse": torch.linalg.inv(dm.double()).to(rest.dtype).contiguous(),
            "tet_volume": volume,
            "face_tet_ids": face_tet_ids,
            "graph_edges": graph_edges,
        }
        return geometry, vertex_volume
