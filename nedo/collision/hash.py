from dataclasses import dataclass, replace

import torch
import triton

from ..config import SolverConfig
from ..state import ContactPairs
from ..warp_utils import recording
from .counting import CountingEngine
from .hash_kernels import (
    grid_centers_extent,
    grid_keys_histogram,
    pack,
    pack_primitives,
    query_contacts,
    query_cross_edges,
)

_DEFAULT_ROW_CAPACITY = {"vt": 256, "ee": 512}


def _build_grid(positions, primitives, radius, pair_margin):
    count = len(primitives)
    counts = primitives.new_zeros(64**3)
    extent = primitives.new_zeros(1)
    keys = primitives.new_empty(count)
    cell = positions.new_empty(1)
    centers = positions.new_empty((3, count))
    grid = (triton.cdiv(count, 256),)
    grid_centers_extent[grid](positions, primitives, centers, extent, count, primitives.shape[1], 256)
    grid_keys_histogram[grid](*centers.unbind(), extent, keys, counts, cell, radius, count, pair_margin, 256)
    offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0, dtype=torch.int32)))
    # Stable sort preserves spatial ordering within each cell and keeps capped queries deterministic.
    order = torch.argsort(keys, stable=True).int()
    return keys, cell, offsets, order


def _query_bipartite_kind(positions, dst_prim, rows, radius, epsilon, *, is_vt, src_edges=None):
    device = positions.device
    empty_i32 = torch.empty(0, dtype=torch.int32, device=device)
    n = len(dst_prim)
    if not n or not rows:
        return empty_i32, empty_i32
    k = dst_prim.shape[1]
    keys, cell, offsets, order = _build_grid(positions, dst_prim, radius, pair_margin=not is_vt)
    verts = dst_prim.new_empty((k, n))
    coords = positions.new_empty((k * 3, n))
    pack_primitives[(triton.cdiv(n, 256),)](positions, dst_prim, order, verts, coords, n, k, 256)
    cap = 64
    while True:
        targets = torch.empty((rows, cap), dtype=torch.int32, device=device)
        counts = torch.empty(rows, dtype=torch.int32, device=device)
        if is_vt:
            query_contacts[(rows,)](
                positions, order, keys, offsets, verts, coords, empty_i32, empty_i32,
                targets, counts, cell, radius, epsilon, n, cap, 64, True, False,
                num_warps=1, enable_fp_fusion=False,
            )
        else:
            query_cross_edges[(rows,)](
                positions, src_edges, order, offsets, verts, coords, targets, counts,
                cell, radius, epsilon, n, cap, 64, num_warps=1, enable_fp_fusion=False,
            )
        max_count = int(counts.max())
        if max_count <= cap:
            break
        cap = triton.next_power_of_2(max_count)
    out_offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    total = int(out_offsets[-1])
    if not total:
        return empty_i32, empty_i32
    src = torch.empty(total, dtype=torch.int32, device=device)
    dst = torch.empty(total, dtype=torch.int32, device=device)
    pack[(triton.cdiv(rows, 4),)](counts, targets, out_offsets, src, dst, rows, cap, 4, 32, num_warps=4)
    return src, dst


def query_bipartite(positions, src_count, src_edges, dst_faces, dst_edges, radius, epsilon):
    """Query cloth vertices/edges against a separate primitive set (e.g. large static colliders)."""
    vt_v, vt_f = _query_bipartite_kind(positions, dst_faces, src_count, radius, epsilon, is_vt=True)
    ee_a, ee_b = _query_bipartite_kind(
        positions, dst_edges, len(src_edges), radius, epsilon, is_vt=False, src_edges=src_edges,
    )
    return vt_v, vt_f, ee_a, ee_b


def _filter_offsets(kind, keys, primitive, rows):
    if not keys.numel():
        return None
    first = keys // len(primitive)
    second = keys % len(primitive)
    if kind == "vt":
        extra = (first[:, None] != primitive[second]).all(dim=1)
    else:
        a, b = primitive[first].unbind(1)
        c, d = primitive[second].unbind(1)
        extra = (a != c) & (a != d) & (b != c) & (b != d)
    if not extra.any():
        return None
    boundaries = torch.arange(rows + 1, device=keys.device) * len(primitive)
    return torch.searchsorted(keys, boundaries, out_int32=True)


@dataclass
class _QuerySlot:
    kind: str
    primitives: torch.Tensor
    filters: torch.Tensor
    filter_offsets: torch.Tensor | None
    limit: int | None
    capacity: int
    targets: torch.Tensor | None
    counts: torch.Tensor | None
    kept: torch.Tensor | None = None
    offsets: torch.Tensor | None = None

    @property
    def is_vt(self) -> bool:
        return self.kind == "vt"


class GridQuery:
    """Captured or eager broad and narrow phase for VT and undirected EE pairs."""

    def __init__(self, detector, positions, radius, epsilon, capacities, *, capture=True):
        model = detector.model
        config = detector.config
        device = positions.device
        self.positions = positions.contiguous().clone()
        self.radius = radius
        self.epsilon = epsilon
        self.capacities = capacities

        vt_cap, ee_cap = capacities
        faces = model.faces.int().contiguous()
        edges = model.edges.int().contiguous()
        n_verts = len(positions)
        n_edges = len(edges)

        use_counting = (
            config.collision_backend == "counting"
            and config.vt_buffer_size is None
            and config.ee_buffer_size is None
            and device.type == "cuda"
        )
        if use_counting:
            vt_cap = max(vt_cap, min(max(n_verts * 64, 131072), 4_194_304))
            ee_cap = max(ee_cap, min(max(n_edges * 64, 262144), 8_388_608))
            self.capacities = (vt_cap, ee_cap)

        self.vt = _QuerySlot(
            kind="vt",
            primitives=faces,
            filters=model.vertex_triangle_filter,
            filter_offsets=None if use_counting else _filter_offsets("vt", model.vertex_triangle_filter, faces, n_verts),
            limit=config.vt_buffer_size,
            capacity=vt_cap,
            targets=None if use_counting else torch.empty((n_verts, vt_cap), dtype=torch.int32, device=device),
            counts=None if use_counting else torch.empty(n_verts, dtype=torch.int32, device=device),
        )
        self.ee = _QuerySlot(
            kind="ee",
            primitives=edges,
            filters=model.edge_edge_filter,
            filter_offsets=None if use_counting else _filter_offsets("ee", model.edge_edge_filter, edges, n_edges),
            limit=config.ee_buffer_size,
            capacity=ee_cap,
            targets=None if use_counting else torch.empty((n_edges, ee_cap), dtype=torch.int32, device=device),
            counts=None if use_counting else torch.empty(n_edges, dtype=torch.int32, device=device),
        )
        self.slots = (self.vt, self.ee)
        self.counting = None
        if use_counting:
            cached_filters = getattr(detector, "_counting_filters", None)
            self.counting = CountingEngine(
                positions, faces, edges, model.vertex_triangle_filter, model.edge_edge_filter,
                radius, epsilon, (vt_cap, ee_cap), getattr(model, "cloth_counts", None),
                cached_filters=cached_filters, live=getattr(detector, "live", None),
                wholes=getattr(detector, "wholes", None),
            )
            if cached_filters is None:
                detector._counting_filters = (self.counting.vt_flt, self.counting.ee_flt)
        self.summary = None
        self.graph = None

        if capture:
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                self.calculate()
            torch.cuda.current_stream(device).wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with recording(self, self.graph, stream=stream):
                self.calculate()

    def _query_slot(self, slot: _QuerySlot):
        prim = slot.primitives
        n = len(prim)
        if not n:
            slot.counts.zero_()
            return
        keys, cell, offsets, order = _build_grid(self.positions, prim, self.radius, pair_margin=not slot.is_vt)
        vertices = prim.new_empty((prim.shape[1], n))
        coordinates = self.positions.new_empty((prim.shape[1] * 3, n))
        has_filter = slot.filter_offsets is not None
        pack_primitives[(triton.cdiv(n, 256),)](
            self.positions, prim, order, vertices, coordinates, n, prim.shape[1], 256,
        )
        query_contacts[(len(slot.counts),)](
            self.positions, order, keys, offsets, vertices, coordinates,
            slot.filters, slot.filter_offsets if has_filter else keys,
            slot.targets, slot.counts, cell, self.radius, self.epsilon,
            n, slot.capacity, 64, slot.is_vt, has_filter,
            num_warps=1, enable_fp_fusion=False,
        )

    def calculate(self):
        if self.counting is not None:
            self.summary = self.counting.run(self.positions)
            return
        summary = []
        for slot in self.slots:
            self._query_slot(slot)
            if slot.limit is None:
                slot.kept = slot.counts
            else:
                slot.kept = slot.counts.clamp_max(slot.limit)
            slot.offsets = torch.cat((slot.counts.new_zeros(1), slot.kept.cumsum(0)))
            max_count = slot.counts.max() if slot.counts.numel() else slot.counts.new_zeros(())
            summary.append(slot.offsets[-1])
            summary.append(max_count)
        self.summary = torch.stack(summary)

    def run(self, positions):
        self.positions.copy_(positions)
        if self.graph is None:
            self.calculate()
        else:
            self.graph.replay()
        return self.summary

    def _pack_slot(self, slot: _QuerySlot, size: int):
        storage = slot.counts.new_empty((2, triton.next_power_of_2(max(size, 1))), dtype=torch.int32)
        sources, targets = storage[:, :size].unbind()
        if size:
            pack[(triton.cdiv(len(slot.counts), 4),)](
                slot.kept, slot.targets, slot.offsets, sources, targets,
                len(slot.counts), slot.capacity, 4, 32, not slot.is_vt, num_warps=4,
            )
        return sources, targets

    def pairs(self, summary) -> ContactPairs:
        vt_total, _, ee_total, _ = summary
        if self.counting is not None:
            return self.counting.pairs(vt_total, ee_total)
        vertex_ids, face_ids = self._pack_slot(self.vt, vt_total)
        edge_a, edge_b = self._pack_slot(self.ee, ee_total)
        return ContactPairs(vertex_ids, face_ids, edge_a, edge_b)


def _next_capacity(slot: _QuerySlot, observed_max: int) -> int:
    if slot.limit is not None or observed_max <= slot.capacity:
        return slot.capacity
    return triton.next_power_of_2(observed_max)


class Detector:
    """Managed spatial-hash contact detector with automatic row-capacity growth."""

    def __init__(self, model, config: SolverConfig | None = None):
        self.model = model
        self.config = config or SolverConfig()
        self.buffers = {}
        self.captured_query = None
        self.query_key = None

    def get_query(self, positions, radius, epsilon, capture) -> GridQuery:
        config = self.config
        limits = (config.vt_buffer_size, config.ee_buffer_size)
        key = (config.collision_backend, radius, epsilon, limits, positions.device, positions.shape, capture)
        if key != self.query_key:
            vt_reserve, ee_reserve = config.grid_row_reserve or (0, 0)
            vt_cap = config.vt_buffer_size or max(_DEFAULT_ROW_CAPACITY["vt"], vt_reserve)
            ee_cap = config.ee_buffer_size or max(_DEFAULT_ROW_CAPACITY["ee"], ee_reserve)
            self.captured_query = GridQuery(self, positions, radius, epsilon, (vt_cap, ee_cap), capture=capture)
            self.query_key = key
        return self.captured_query

    def collect_pairs(self, query: GridQuery, summary) -> ContactPairs:
        _, vt_max, _, ee_max = summary
        capacities = (_next_capacity(query.vt, vt_max), _next_capacity(query.ee, ee_max))
        if capacities != query.capacities:
            query = GridQuery(
                self, query.positions, query.radius, query.epsilon, capacities,
                capture=query.graph is not None,
            )
            self.captured_query = query
            summary = query.run(query.positions).tolist()
        if query.counting is None:
            self.buffers["vt"] = (query.vt.targets, query.vt.counts)
            self.buffers["ee"] = (query.ee.targets, query.ee.counts)
        return query.pairs(summary)

    @torch.no_grad()
    def detect(self, positions, radius, *, edge_eps=None, capture=True) -> ContactPairs:
        epsilon = self.config.edge_eps if edge_eps is None else edge_eps
        query = self.get_query(positions.float(), radius, epsilon, capture)
        return self.collect_pairs(query, query.run(positions).tolist())


class SurfaceDetector(Detector):
    """Run contact queries only on boundary vertices of a tetrahedral mesh, and on those of edges without a face, as a line has."""

    def __init__(self, model, config: SolverConfig | None = None):
        ids = torch.cat((model.faces.flatten(), model.edges.flatten())).unique()
        local = torch.full((len(model.rest),), -1, dtype=torch.long, device=ids.device)
        local[ids] = torch.arange(len(ids), device=ids.device)
        keys, nf = model.vertex_triangle_filter, len(model.faces)
        local_vt = (local[keys // nf] * nf + keys % nf).sort().values
        surface_model = replace(
            model,
            rest=model.rest[ids].contiguous(),
            faces=local[model.faces].contiguous(),
            edges=local[model.edges].contiguous(),
            vertex_triangle_filter=local_vt,
        )
        super().__init__(surface_model, config)
        self.surface_ids = ids.to(torch.int32).contiguous()
        rest_radius = self.config.rest_exclusion_radius
        if rest_radius > 0.0:
            self._add_rest_exclusions(rest_radius)

    @torch.no_grad()
    def _add_rest_exclusions(self, radius: float):
        uncapped = replace(self.config, vt_buffer_size=None, ee_buffer_size=None)
        pairs = Detector(self.model, uncapped).detect(self.model.rest, radius, capture=False)
        nf, ne = len(self.model.faces), len(self.model.edges)
        vt = pairs.vertex_ids.to(torch.int64) * nf + pairs.face_ids.to(torch.int64)
        ea, eb = pairs.edge_a.to(torch.int64), pairs.edge_b.to(torch.int64)
        ee = torch.cat((ea * ne + eb, eb * ne + ea))
        self.model = replace(
            self.model,
            vertex_triangle_filter=torch.cat((self.model.vertex_triangle_filter, vt)).unique(sorted=True),
            edge_edge_filter=torch.cat((self.model.edge_edge_filter, ee)).unique(sorted=True),
        )

    @torch.no_grad()
    def detect(self, positions, radius, *, edge_eps=None, capture=True) -> ContactPairs:
        surface = positions[self.surface_ids]
        pairs = super().detect(surface, radius, edge_eps=edge_eps, capture=capture)
        return ContactPairs(self.surface_ids[pairs.vertex_ids], pairs.face_ids, pairs.edge_a, pairs.edge_b,
                            bucket_ends=pairs.bucket_ends, bucket_radius=pairs.bucket_radius)
