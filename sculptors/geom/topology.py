"""Mesh topology: edge statistics, components, cleanup and hole filling."""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch

from ..utils.mesh import Mesh


def edge_face_counts(faces: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Unique undirected edges (E, 2) and how many faces use each."""
    e = torch.cat([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = torch.sort(e, dim=1).values
    return torch.unique(e, dim=0, return_counts=True)


def topology_report(mesh: Mesh) -> Dict[str, float]:
    """Counts used across the library: boundary / non-manifold edges, components, watertightness."""
    if mesh.num_faces == 0:
        return {"edges": 0, "boundary_edges": 0, "non_manifold_edges": 0, "non_manifold_edge_ratio": 0.0,
                "connected_components": 0, "watertight": False}
    edges, counts = edge_face_counts(mesh.faces)
    boundary = int((counts == 1).sum())
    non_manifold = int((counts > 2).sum())
    return {
        "edges": int(edges.shape[0]),
        "boundary_edges": boundary,
        "non_manifold_edges": non_manifold,
        "non_manifold_edge_ratio": non_manifold / max(1, edges.shape[0]),
        "connected_components": connected_components(mesh),
        "watertight": boundary == 0 and non_manifold == 0,
    }


def is_watertight(mesh: Mesh) -> bool:
    if mesh.num_faces == 0:
        return False
    _, counts = edge_face_counts(mesh.faces)
    return bool((counts == 2).all())


def connected_components(mesh: Mesh) -> int:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components as cc

    used = torch.unique(mesh.faces).numel()
    f = mesh.faces.cpu().numpy()
    rows = np.concatenate([f[:, 0], f[:, 1]])
    cols = np.concatenate([f[:, 1], f[:, 2]])
    n = mesh.num_vertices
    count, _ = cc(coo_matrix((np.ones(rows.shape[0]), (rows, cols)), shape=(n, n)), directed=False)
    return int(count - (n - used))  # unreferenced vertices are not components


def remove_small_components(mesh: Mesh, min_area_fraction: float = 1e-5) -> Mesh:
    """Drop connected components whose surface area is below ``min_area_fraction`` of the total."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components as cc

    if mesh.num_faces == 0:
        return mesh
    f = mesh.faces.cpu().numpy()
    rows, cols = np.concatenate([f[:, 0], f[:, 1]]), np.concatenate([f[:, 1], f[:, 2]])
    n = mesh.num_vertices
    count, labels = cc(coo_matrix((np.ones(rows.shape[0]), (rows, cols)), shape=(n, n)), directed=False)
    face_label = torch.as_tensor(labels[f[:, 0]], dtype=torch.long, device=mesh.device)
    area = torch.zeros(count, device=mesh.device).index_add_(0, face_label, mesh.face_areas())
    keep = (area >= min_area_fraction * area.sum())[face_label]
    if bool(keep.all()):
        return mesh
    return Mesh(mesh.vertices, mesh.faces[keep], mesh.normals, mesh.uvs, mesh.vertex_attrs).compact()


def merge_vertices(mesh: Mesh, tolerance: float = 0.0) -> Mesh:
    """Weld vertices at the same position (after rounding to ``tolerance``) and drop degenerate faces."""
    v = mesh.vertices
    key = torch.round(v / tolerance).long() if tolerance > 0 else v
    _, inv = torch.unique(key, dim=0, return_inverse=True)
    first = torch.full((int(inv.max()) + 1,), v.shape[0], dtype=torch.long, device=v.device)
    first.scatter_reduce_(0, inv, torch.arange(v.shape[0], device=v.device), reduce="amin")
    faces = inv[mesh.faces]
    ok = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    return mesh.select_vertices(first, faces[ok])


def fill_holes(mesh: Mesh, max_edges: int = 0) -> Mesh:
    """Close boundary loops with a triangle fan around their centroid.

    ``max_edges`` > 0 leaves loops longer than that open (0 fills everything).
    Only vertex positions are kept for the new centre vertices; other vertex
    attributes are dropped when any hole is filled.
    """
    f = mesh.faces.cpu().numpy()
    half = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    n = mesh.num_vertices
    keys = half[:, 0] * n + half[:, 1]
    boundary = half[~np.isin(keys, half[:, 1] * n + half[:, 0])]
    if boundary.shape[0] == 0:
        return mesh
    nxt = {}
    for a, b in boundary:
        nxt.setdefault(int(a), int(b))  # pinched vertices keep their first outgoing edge
    verts = [mesh.vertices.cpu()]
    new_faces = []
    visited = set()
    next_index = n
    for start in list(nxt):
        if start in visited:
            continue
        loop, cur = [], start
        while cur in nxt and cur not in visited:
            visited.add(cur)
            loop.append(cur)
            cur = nxt[cur]
        if cur != start or len(loop) < 3 or (max_edges and len(loop) > max_edges):
            continue
        if len(loop) == 3:
            new_faces.append([loop[2], loop[1], loop[0]])
            continue
        verts.append(verts[0][loop].mean(0, keepdim=True))
        for i, a in enumerate(loop):
            new_faces.append([loop[(i + 1) % len(loop)], a, next_index])  # reversed boundary edge
        next_index += 1
    if not new_faces:
        return mesh
    faces = torch.cat([mesh.faces.cpu(), torch.tensor(new_faces, dtype=torch.long)])
    return Mesh(torch.cat(verts), faces).to(mesh.device)
