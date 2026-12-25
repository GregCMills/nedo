"""Room for a mesh that changes: a solver's arrays are longer than the mesh needs, and Solver.load()
writes another mesh into them.

A captured CUDA graph keeps the addresses, sizes and plain numbers it was recorded with, and reads what
the addresses hold at every replay. So a cut that splits vertices needs no new solver as long as the new
mesh fits the room.

Entries past the mesh do nothing. Spare vertices are pinned and have no mass: the network leaves pinned
vertices out of its means, and nothing refers to them. Spare faces, edges, hinges and cells name the last
vertex, `idle`, throughout, and their kernels skip them. The contact search counts only `live` ones.
Every load() writes all of every array, so nothing of the mesh before stays behind.
"""
from dataclasses import dataclass, fields, replace

import torch
import warp as wp

from ..collision.counting import _k_build_bloom
from ..collision.hash import Detector
from ..state import ContactPairs
from ..warp_utils import KernelLauncher, from_torch, warp_stream


class OutOfRoom(Exception):
    """A mesh that does not fit. The solver it was meant for must be replaced."""


@dataclass(frozen=True)
class Room:
    """How many of each a solver's arrays hold. pins: indices of pinned and spare vertices. degree: most
    neighbours of a vertex, itself included. divided: the number of vertices by which the network divides them
    among the GPU's threads (nn/fused.py). With the same one, the amount of room changes no digit of a result.
    None: all of them, room included."""

    vertices: int
    faces: int
    edges: int
    hinges: int
    tets: int
    pins: int
    degree: int
    divided: int | None = None

    def __post_init__(self):
        if self.pins > self.vertices:
            raise ValueError("More pins than vertices")

    @property
    def idle(self):
        """The vertex that spare entries name. It is never part of a mesh."""
        return self.vertices - 1


# What each array of a Model is counted by, and what a spare entry holds. None: the idle vertex.
_ARRAYS = dict(
    rest=("vertices", 0), vertex_mass=("vertices", 0), pinned=("vertices", True), friction_ids=("vertices", 0),
    faces=("faces", None), dm_inverse=("faces", 0), face_area=("faces", 0), face_moduli=("faces", 0),
    edges=("edges", None), rest_edge_length=("edges", 1),
    bending_indices=("hinges", None), bending_weight=("hinges", 0),
    tets=("tets", None), tet_dm_inverse=("tets", 0), tet_volume=("tets", 0), tet_stiffness_scale=("tets", 1),
    tet_lame=("tets", 1), tet_viscosity=("tets", 0), tet_bulk=("tets", 0),
)
# The same for every mesh, or worked out anew for each one.
_OTHERS = ("vertex_triangle_filter", "edge_edge_filter", "face_tet_ids", "graph_edges", "friction_table",
           "obstacle_friction_ids")


def lengthen(array, size, spare, kind="entries"):
    """array with spare entries up to size."""
    if len(array) > size:
        raise OutOfRoom(kind)
    longer = array.new_full((size, *array.shape[1:]), spare)
    longer[:len(array)] = array
    return longer


def pad(model, room):
    """model with its arrays lengthened to room."""
    unknown = [f.name for f in fields(model) if isinstance(getattr(model, f.name), torch.Tensor)
               and f.name not in _ARRAYS and f.name not in _OTHERS]
    if unknown:
        raise TypeError(f"Room does not know how these arrays of a Model grow: {', '.join(unknown)}. "
                        "Add them to _ARRAYS in nedo/solver/room.py")
    if len(model.rest) >= room.vertices:  # the idle vertex stays free
        raise OutOfRoom("vertices")
    if room.divided is not None:
        from ..nn.fused import most_vertices

        if len(model.rest) > most_vertices(room.divided):
            raise OutOfRoom("the network's sums")
    out = {name: lengthen(getattr(model, name), getattr(room, kind), room.idle if spare is None else spare, kind)
           for name, (kind, spare) in _ARRAYS.items() if getattr(model, name) is not None}
    empty = model.faces.new_empty(0)
    return replace(model, **out, vertex_triangle_filter=empty, edge_edge_filter=empty, face_tet_ids=None, graph_edges=None)


def in_front(chosen, room, size):
    """The numbers of the chosen vertices, a mask with room, in order, then the idle one up to size. How many
    there are is not asked, so the host need not wait: the caller checks that they fit."""
    order = torch.argsort(~chosen, stable=True)[:size]
    return torch.where(chosen[order], order, room.idle)


def pin_indices(padded, room):
    """The pinned vertices of a model with room, in order, then the spare ones."""
    return in_front(padded.pinned, room, room.pins)


class RoomyDetector(Detector):
    """SurfaceDetector with room: contacts of the vertices on faces, without the pairs that lie closer
    than config.rest_exclusion_radius in the model's rest shape."""

    def __init__(self, model, padded, room, config):
        """model: the mesh as it is, padded: the same with room."""
        device = model.rest.device
        self.room = room
        self.extra = None  # vertices on no face that collide as well (include)
        self.surface_ids = torch.empty(room.vertices, dtype=torch.int32, device=device)
        self.live = torch.zeros(3, dtype=torch.int32, device=device)  # surface vertices, faces, edges
        local = replace(padded, faces=torch.zeros_like(padded.faces, dtype=torch.int32),
                        edges=torch.zeros_like(padded.edges, dtype=torch.int32))
        super().__init__(local, config)
        self._counting_filters = None
        # Finds the pairs that lie close at rest. It shares the faces, edges and counts.
        self.close = Detector(local, replace(config, vt_buffer_size=None, ee_buffer_size=None))
        self.close.live = self.live
        self.load(model)

    def include(self, model, vertices):
        """Let vertices on no face collide as well, such as a liquid's."""
        self.extra = vertices
        self.load(model)

    @torch.no_grad()
    def load(self, model):
        """Take another mesh, without room. Raises OutOfRoom, and is then no longer usable."""
        room, faces, edges = self.room, model.faces, model.edges
        used = torch.zeros(room.vertices, dtype=torch.bool, device=faces.device)
        for ids in (faces.flatten(),) if self.extra is None else (faces.flatten(), self.extra):
            used.index_fill_(0, ids, True)  # used[ids] = True uploads the True and waits
        local = (used.cumsum(0) - 1).to(torch.int32)  # number among the vertices on the surface
        ids = in_front(used, room, room.vertices)
        self.surface_ids.copy_(ids)
        self.model.faces.copy_(lengthen(local[faces], room.faces, 0, "faces"))
        self.model.edges.copy_(lengthen(local[edges], room.edges, 0, "edges"))
        self.live[0] = used.sum()
        self.live[1].fill_(len(faces))
        self.live[2].fill_(len(edges))
        shape = lengthen(model.rest, room.vertices, 0)[ids]
        if self._counting_filters is None:
            self._make_filters(shape)
        self._exclude(shape)

    def _make_filters(self, shape):
        """The tables of pairs never to report, as CountingEngine takes them: a neighbour list and whether to
        use it, whether there are pairs, two bit filters, where each row starts, and the columns. Rows past
        the last one are for pairs that are not there."""
        device, room = shape.device, self.room
        found = self.close.detect(shape, max(self.config.rest_exclusion_radius, 1e-9), capture=False)
        self.pairs = ContactPairs(*(torch.zeros(max(4 * len(pairs), 65536), dtype=torch.int32, device=device)
                                    for pairs in found.tensors()))
        nothing = torch.full((1, 8), -1, dtype=torch.int32, device=device)
        self._counting_filters = tuple(
            (nothing, 0, 1, *(torch.zeros(rows + 1, dtype=torch.int64, device=device) for _ in range(2)),
             torch.zeros(rows + 1, dtype=torch.int32, device=device), torch.zeros(size, dtype=torch.int32, device=device))
            for rows, size in ((room.vertices, len(self.pairs.vertex_ids)), (room.edges, 2 * len(self.pairs.edge_a))))
        self.status, self.fits = (torch.zeros(n, dtype=torch.int32, device=device) for n in (9, 1))

    def _exclude(self, shape):
        """Fill the tables with the pairs that lie too close in this shape. All in arrays of fixed length, so
        that the host need not wait to learn how many there are. `fits` says whether they had room."""
        from .graph import _check_capacity

        query, pairs, found = self.close.captured_query, self.pairs, self.status[4:6]
        query.positions.copy_(shape)
        query.calculate()
        stream = warp_stream(shape.device)
        status = from_torch(self.status)
        wp.launch(_check_capacity, 1, stream=stream, inputs=[
            from_torch(query.summary), len(pairs.vertex_ids), len(pairs.edge_a), query.vt.capacity, query.ee.capacity,
            True, True, from_torch(self.fits), status, status[7:], status[8:]])
        found.mul_(self.fits)  # none of too many
        query.counting.copy_pairs_into(pairs, status)
        a, b = pairs.edge_a, pairs.edge_b
        lists = (pairs.vertex_ids, pairs.face_ids, 1), (torch.cat((a, b)), torch.cat((b, a)), 2)
        for (_, _, _, low, high, starts, held), (rows, columns, times), count in zip(self._counting_filters, lists, found):
            last = len(low) - 1
            there = (torch.arange(len(rows) // times, device=rows.device) < count).repeat(times)
            rows = torch.where(there, rows, last)
            order = (rows.long() * (self.room.faces + self.room.edges) + columns).argsort()
            rows, columns = rows[order].contiguous(), columns[order].contiguous()
            held.copy_(columns)
            counts = torch.zeros(last + 1, dtype=torch.int32, device=rows.device).index_add_(0, rows, torch.ones_like(rows))
            torch.cumsum(counts[:last], 0, dtype=torch.int32, out=starts[1:])
            low.zero_()
            high.zero_()
            wp.launch(_k_build_bloom, len(rows), block_dim=256, stream=stream, inputs=[
                from_torch(rows), from_torch(columns), from_torch(low, dtype=wp.uint64), from_torch(high, dtype=wp.uint64)])

    @torch.no_grad()
    def detect(self, positions, radius, *, edge_eps=None, capture=True) -> ContactPairs:
        pairs = super().detect(positions[self.surface_ids], radius, edge_eps=edge_eps, capture=capture)
        return replace(pairs, vertex_ids=self.surface_ids[pairs.vertex_ids])


def _same(a, b, copies):
    """Whether two attributes of a term differ in nothing but the contents of arrays, which go into copies."""
    # Not inside take_over: a function in there that calls itself stays alive until Python's collector passes,
    # and with it the arrays in `copies`.
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    if isinstance(a, torch.Tensor):
        copies.append((a, b))
        return a.shape == b.shape and a.dtype == b.dtype and a.device == b.device
    if isinstance(a, wp.array):
        return a.shape == b.shape and a.dtype == b.dtype
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y, copies) for x, y in zip(a, b))
    return isinstance(a, KernelLauncher) or bool(a == b)


def take_over(old, new, stop):
    """Give the energy `old`, which runs in a captured graph, the arrays of `new`, the same energy built
    on another mesh, and so on down the energies each is wrapped around (`base`), until `stop`, which both
    share. Returns whether it could: nothing but the contents of arrays may differ. If not, nothing was
    copied, but terms with a load() of their own may have changed.

    A term whose arrays hold more than its mesh defines load(new), which then replaces the copy and
    returns whether it fitted."""
    copies, own = [], []
    while old is not stop or new is not stop:
        if old is stop or new is stop or type(old) is not type(new):
            return False
        mine, other = dict(vars(old)), dict(vars(new))
        for own_sum in (mine, other):
            own_sum.pop("_sum", None)  # where nedo.sums adds up the outermost term: zero between two uses
        below = mine.pop("base", None), other.pop("base", None)
        if None in below:
            return False
        if hasattr(old, "load"):
            own.append((old, new))
        elif mine.keys() != other.keys() or not all(_same(mine[k], other[k], copies) for k in mine):
            return False
        else:
            # A Warp array must be a view of one of the tensors beside it, or its content is not copied.
            memory = {x.data_ptr() for x in mine.values() if isinstance(x, torch.Tensor)}
            inside = [x for v in mine.values() for x in (v if isinstance(v, (list, tuple)) else [v])]
            if any(len(x) and x.ptr not in memory for x in inside if isinstance(x, wp.array)):
                return False
        old, new = below
    if not all(a.load(b) for a, b in own):
        return False
    for a, b in copies:
        a.copy_(b)
    return True
