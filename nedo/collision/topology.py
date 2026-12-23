from itertools import chain

import numpy as np
from scipy import sparse
import torch


def connected_component_labels(edges, node_count=None):
    """The number of each node's connected component. The same as trimesh.graph.connected_component_labels,
    without its import, which takes a quarter of a second at every start."""
    from scipy.sparse import csgraph

    edges = np.asarray(edges, np.int64)
    count = int(edges.max()) + 1 if node_count is None else int(node_count)
    matrix = sparse.coo_matrix((np.ones(len(edges), bool), edges.T), dtype=bool, shape=(count, count))
    return csgraph.connected_components(matrix, directed=False)[1]


def _pair_tensor(items, device) -> torch.Tensor:
    return torch.tensor(items, dtype=torch.long, device=device).reshape(-1, 2)


def mesh_topology(faces: torch.Tensor):
    device = faces.device
    if not len(faces):
        empty = torch.empty((0, 2), dtype=torch.long, device=device)
        return empty, empty.clone(), empty.clone()
    f = faces.detach().cpu().numpy().astype(np.int64, copy=False)
    nf = len(f)
    e0 = np.concatenate((f[:, 0], f[:, 1], f[:, 2]))
    e1 = np.concatenate((f[:, 1], f[:, 2], f[:, 0]))
    u = np.minimum(e0, e1)
    v = np.maximum(e0, e1)
    face_ids = np.tile(np.arange(nf, dtype=np.int64), 3)
    stride = int(v.max()) + 1
    keys = u * stride + v
    order = np.argsort(keys, kind="mergesort")
    keys_s = keys[order]
    u_s = u[order]
    v_s = v[order]
    f_s = face_ids[order]
    first = np.empty(len(keys_s), dtype=bool)
    first[0] = True
    first[1:] = keys_s[1:] != keys_s[:-1]
    starts = np.flatnonzero(first)
    counts = np.diff(np.append(starts, len(keys_s)))
    if counts.max() > 2:
        raise ValueError("cloth edges must belong to at most two triangles")
    edges_np = np.stack((u_s[starts], v_s[starts]), axis=1)
    hinge_pos = starts[counts == 2]
    if len(hinge_pos):
        f0 = f_s[hinge_pos]
        f1 = f_s[hinge_pos + 1]
        face_pairs_np = np.stack((np.minimum(f0, f1), np.maximum(f0, f1)), axis=1)
        shared_edges_np = np.stack((u_s[hinge_pos], v_s[hinge_pos]), axis=1)
    else:
        face_pairs_np = np.empty((0, 2), dtype=np.int64)
        shared_edges_np = np.empty((0, 2), dtype=np.int64)
    return (
        torch.from_numpy(edges_np).to(device),
        torch.from_numpy(face_pairs_np).to(device),
        torch.from_numpy(shared_edges_np).to(device),
    )


def vertex_incidence(elements, vertices):
    if isinstance(elements, np.ndarray):
        rows = np.repeat(np.arange(len(elements), dtype=np.int64), elements.shape[1])
        cols = elements.ravel()
    else:
        counts = np.fromiter(map(len, elements), dtype=np.int64)
        rows = np.repeat(np.arange(len(elements), dtype=np.int64), counts)
        cols = np.fromiter(chain.from_iterable(elements), dtype=np.int64)
    return sparse.csr_matrix((np.ones(len(cols), dtype=bool), (rows, cols)),
                             shape=(len(elements), vertices))


def sparse_pair_keys(matrix):
    matrix.eliminate_zeros()
    matrix.sort_indices()
    entries = matrix.tocoo()
    return torch.from_numpy(entries.row.astype(np.int64) * matrix.shape[1] + entries.col)


def contact_filter_keys(faces, edges, vertex_count, rings):
    face_vertices = vertex_incidence(faces.detach().cpu().numpy(), vertex_count)
    edge_vertices = vertex_incidence(edges.detach().cpu().numpy(), vertex_count)
    adjacent = edge_vertices.T @ edge_vertices
    near = sparse.eye(vertex_count, dtype=bool, format="csr")
    for _ in range(rings - 1):
        near = near @ adjacent
    vt = near @ face_vertices.T
    ee = edge_vertices @ near @ edge_vertices.T
    ee.setdiag(False)
    return tuple(sparse_pair_keys(matrix.tocsr()).to(faces.device) for matrix in (vt, ee))


def stitch_contact_filter_keys(faces, edges, vertex_count, rings, indices, ratios):
    f = faces.detach().cpu().numpy()
    e = edges.detach().cpu().numpy()
    s = indices.detach().cpu().numpy()
    r = ratios.detach().cpu().numpy()
    nv = int(vertex_count)

    endpoint_mask = (r == 0) | (r == 1)
    endpoints = s[endpoint_mask]
    partners = np.where(r[endpoint_mask] == 0, endpoints[:, 1], endpoints[:, 2])
    groups = connected_component_labels(np.column_stack((endpoints[:, 0], partners)), node_count=nv)
    inserted = {}
    for (i, j, k), ratio in zip(s, r):
        if 0 < ratio < 1:
            inserted.setdefault(tuple(sorted((groups[j], groups[k]))), set()).add(groups[i])

    edge_vertices = []
    neighbors = [set() for _ in range(nv)]
    for j, k in e:
        gj, gk = groups[j], groups[k]
        verts = {gj, gk} | inserted.get(tuple(sorted((gj, gk))), set())
        edge_vertices.append(verts)
        for v in verts:
            neighbors[v].update(verts - {v})
    face_vertices = []
    for a, b, c in f:
        ga, gb, gc = groups[a], groups[b], groups[c]
        verts = {ga, gb, gc}
        for pair in ((ga, gb), (gb, gc), (gc, ga)):
            verts.update(inserted.get(tuple(sorted(pair)), set()))
        face_vertices.append(verts)
    adjacent = vertex_incidence(neighbors, nv)
    near = sparse.eye(nv, dtype=bool, format="csr")
    for _ in range(int(rings) - 1):
        near = near + near @ adjacent
    fv = vertex_incidence(face_vertices, nv)
    ev = vertex_incidence(edge_vertices, nv)
    vt = near[groups] @ fv.T
    ee = ev @ near @ ev.T
    ee.setdiag(False)
    return sparse_pair_keys(vt).to(faces.device), sparse_pair_keys(ee).to(faces.device)


def _spread_bits_10(n: torch.Tensor) -> torch.Tensor:
    n = (n | (n << 16)) & 0x030000FF
    n = (n | (n << 8)) & 0x0300F00F
    n = (n | (n << 4)) & 0x030C30C3
    n = (n | (n << 2)) & 0x09249249
    return n


def morton_mesh_permutation(rest: torch.Tensor, faces: torch.Tensor):
    lo = rest.amin(0)
    span = (rest.amax(0) - lo).clamp_min(1e-6)
    q = ((rest - lo) / span * 1023.0).clamp(0, 1023).to(torch.int64)
    code = _spread_bits_10(q[:, 0]) | (_spread_bits_10(q[:, 1]) << 1) | (_spread_bits_10(q[:, 2]) << 2)
    perm = torch.argsort(code)
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(len(perm), device=rest.device)
    face_order = torch.argsort(inv_perm[faces].amin(1))
    return perm, inv_perm, face_order
