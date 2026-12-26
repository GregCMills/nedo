"""Soft cells that hang on rigid bodies: a cell with corners among a body's points (rigid.py).

Such a corner goes where its body goes, and the force that the cell puts on it is in the gradient like that of any
other point, so the body feels it. What is added here is how strongly those cells resist a move and a turn of the
body, for its Newton step. Without that a body that is light for the cells it hangs on would answer each push as if
nothing held it, go too far, and further back in the next iteration.

The guard (guard.py) has to know of the bodies as well. It takes the point with the smallest force on the free points
for the best one, and in free flight that is nothing, however deep a body is in the floor: when the floor then held
the body back, the pull on the cells looked like a step size that runs away, and the solver went back to free flight.
So what is left on a body at the start of a time step counts there too.

Nothing is worked out for a body that is led: it goes where it is told, however strongly it is held. Of a cell between a led
and a free one the free one's share is, as if both were free.

A cell with corners on several bodies counts as many times for each of them: the bodies are solved as if the others
stood still, and that keeps two of them from both making up for the same push.
"""
import torch
import warp as wp

from ..warp_utils import from_torch
from .guard import _BEST, _FIRST
from .rigid import Bodies, Part, Units, add_part, add_together, any_beside, in_units, warps

wp.set_module_options({"enable_backward": False})


@wp.func
def stiffer(stretch: wp.vec3, along: wp.mat33, squeeze: wp.vec3, turning: wp.vec3, mu: float, lam: float):
    """The matrix of a cell for one body, as the last 21 numbers of a row. stretch, along: the sums over its corners
    on the body of their rest gradients, and of those times their arms (a column for each axis). squeeze, turning: how
    its volume changes by a move and by a turn."""
    k3 = mu * wp.dot(stretch, stretch) * wp.identity(3, dtype=wp.float32) + lam * wp.outer(squeeze, squeeze)
    middle, spread = wp.vec3(0.0), wp.mat33(0.0)
    for a in range(3):
        r = wp.vec3(along[0, a], along[1, a], along[2, a])
        middle += stretch[a] * r
        spread += wp.dot(r, r) * wp.identity(3, dtype=wp.float32) - wp.outer(r, r)
    kr = -mu * wp.skew(middle) + lam * wp.outer(squeeze, turning)
    rr = mu * spread + lam * wp.outer(turning, turning)
    out = Part()
    slot = int(6)
    for i in range(3):
        for j in range(i, 3):
            out[slot] = k3[i, j]
            slot += 1
        for j in range(3):
            out[slot] = kr[i, j]
            slot += 1
    for i in range(3):
        for j in range(i, 3):
            out[slot] = rr[i, j]
            slot += 1
    return out


@wp.kernel(module="unique", grid_stride=False, module_options={"enable_backward": False})
def _hold(b: Bodies, cells: wp.array[wp.int32], tets: wp.array2d[wp.int32], dm_inverse: wp.array[wp.mat33],
          stiffness: wp.array[wp.vec2], x: wp.array[wp.vec3]):
    # A thread without a cell works on the first one and keeps the result to itself. With a condition around the
    # calculation the compiler rounds it differently.
    spare = wp.tid() >= cells.shape[0]
    t = cells[wp.where(spare, 0, wp.tid())]
    if t < 0:
        spare, t = True, 0
    ids = wp.vec4i(tets[t, 0], tets[t, 1], tets[t, 2], tets[t, 3])
    owners = wp.vec4i(b.owner[ids[0]], b.owner[ids[1]], b.owner[ids[2]], b.owner[ids[3]])
    # What is worked out here goes to the body's own row alone, and _newton, which comes next, reads none of a led body.
    free = False
    for i in range(4):
        free = free or (owners[i] >= 0 and b.held[wp.max(owners[i], 0)] == 0)
    if not any_beside(free and not spare):
        return
    dm = dm_inverse[t]
    f = wp.matrix_from_cols(x[ids[1]] - x[ids[0]], x[ids[2]] - x[ids[0]], x[ids[3]] - x[ids[0]]) * dm
    f0 = wp.vec3(f[0, 0], f[1, 0], f[2, 0])
    f1 = wp.vec3(f[0, 1], f[1, 1], f[2, 1])
    f2 = wp.vec3(f[0, 2], f[1, 2], f[2, 2])
    volume = wp.matrix_from_cols(wp.cross(f1, f2), wp.cross(f2, f0), wp.cross(f0, f1))  # how J changes with f
    g = wp.matrix_from_rows(-(dm[0] + dm[1] + dm[2]), dm[0], dm[1], dm[2])
    times = float(0.0)
    for i in range(4):
        new = owners[i] >= 0
        for j in range(i):
            new = new and owners[j] != owners[i]
        if new:
            times += 1.0
    first, units = int(-1), Units()
    for i in range(4):
        k = owners[i]
        new = k >= 0
        for j in range(i):
            new = new and owners[j] != k
        if not new:
            continue
        stretch, along, squeeze, turning = wp.vec3(0.0), wp.mat33(0.0), wp.vec3(0.0), wp.vec3(0.0)
        for j in range(4):
            if owners[j] == k:
                arm = wp.vec3(wp.vec3d(x[ids[j]]) - b.c_at[k])
                way = wp.vec3(g[j, 0], g[j, 1], g[j, 2])
                c = volume * way
                stretch += way
                along += wp.outer(arm, way)
                squeeze += c
                turning += wp.cross(arm, c)
        part = stiffer(stretch, along, squeeze, turning, times * stiffness[t][0], times * stiffness[t][1])
        if spare or b.held[k] != 0:
            continue
        if first < 0:  # nearly every cell hangs on one body only
            first = k
            units = in_units(b, k, k, part)
        else:
            add_part(b, k, k, part)
    add_together(wp.where(first < 0, -1, first * b.mass.shape[0] + first), units, b.sums, b.touch)


@wp.kernel
def _tell(worst: wp.array[float], free: wp.array[float], started: wp.array[int], sizes: wp.array[float]):
    """Spread over the free points, as the guard measures: no cells that carry this force can pull harder on them."""
    if started[0] != 0:
        size = worst[0] / wp.sqrt(wp.max(free[0], 1.0))
        sizes[_FIRST] = wp.sqrt(sizes[_FIRST] * sizes[_FIRST] + size * size)
        sizes[_BEST] = wp.sqrt(sizes[_BEST] * sizes[_BEST] + size * size)
    started[0] = 0
    worst[0] = 0.0


@wp.kernel
def _new_step(started: wp.array[int]):
    started[0] = 1


class Hung:
    """For the bodies of one RigidBodies. The number of cells stays the same, whatever solver has them."""

    def __init__(self, owner, tets, count):
        self.cells = self.find(owner, tets)
        self.cells_wp = from_torch(self.cells)
        self.carries = torch.zeros(count, dtype=torch.int32, device=tets.device)
        self.worst, self.free = torch.zeros(1, device=tets.device), torch.zeros(1, device=tets.device)
        self.started = torch.zeros(1, dtype=torch.int32, device=tets.device)
        self.carries_wp, self.worst_wp, self.free_wp, self.started_wp = map(from_torch, (self.carries, self.worst, self.free, self.started))

    def mark(self, owner, tets):
        """Which bodies have hanging cells, and on how many points of those."""
        corners = tets.long()[self.cells.long()]
        self.carries.zero_()
        self.carries[owner[corners][owner[corners] >= 0].long()] = 1
        self.free.fill_(float((owner[tets.long().unique()] < 0).sum()))

    def begin(self, launch):
        launch(_new_step, 1, [self.started_wp])

    def tell(self, launch, guard):
        """After the first solve of a time step."""
        launch(_tell, 1, [self.worst_wp, self.free_wp, self.started_wp, from_torch(guard.sizes)])

    @staticmethod
    def find(owner, tets):
        return (owner[tets.long()] >= 0).any(1).nonzero().flatten().to(torch.int32).contiguous()

    @staticmethod
    def of(owner, tets, count):
        """None if no cell hangs on a body."""
        return Hung(owner, tets, count) if tets is not None and len(Hung.find(owner, tets)) else None

    def fit(self, owner, tets):
        """The same cells in another mesh, where they have other numbers."""
        cells = self.find(owner, tets)
        if len(cells) != len(self.cells):
            raise ValueError("Another number of cells hangs on the rigid bodies than before")
        self.cells.copy_(cells)

    def hold(self, launch, struct, solver, x, whole=False):
        """Add to each body's matrix. whole: the rows are those of whole objects (joined.py)."""
        from .hung_fibre import hold_fibres
        from .hung_skin import hold_skin

        if not whole:
            hold_skin(launch, struct, solver, x)
        cells = solver.built_in
        stiffness = cells._held if solver.model.tet_lame is not None else None
        if stiffness is None:
            raise ValueError("Cells that hang on rigid bodies need a tet_lame")
        launch(_hold, warps(len(self.cells)), [struct, self.cells_wp, cells._tets_wp, cells._dm_inv_wp,
                                        from_torch(stiffness, dtype=wp.vec2), from_torch(x, dtype=wp.vec3)])
        if not whole:
            hold_fibres(launch, struct, solver, self.cells_wp, len(self.cells), x)
