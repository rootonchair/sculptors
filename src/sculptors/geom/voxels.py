"""Attributes stored on a sparse set of voxels, read back at arbitrary points."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch

_CORNERS = torch.tensor([[i & 1, i >> 1 & 1, i >> 2 & 1] for i in range(8)])


def _keys(coords: torch.Tensor, resolution: int) -> torch.Tensor:
    c = coords.long()
    return (c[:, 0] * resolution + c[:, 1]) * resolution + c[:, 2]


def _nearest_voxel(points: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    """Row of the voxel whose centre is nearest to each point (grid units)."""
    from scipy.spatial import cKDTree

    tree = cKDTree(coords.cpu().numpy() + 0.5)
    return torch.as_tensor(tree.query(points.cpu().numpy(), workers=-1)[1], device=points.device)


def sample_voxels(coords: torch.Tensor, attrs: torch.Tensor, resolution: int, points: torch.Tensor,
                  aabb: Sequence[Sequence[float]] = ((-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)), fallback: Optional[str] = "nearest",
                  chunk_size: int = 1 << 20) -> Tuple[torch.Tensor, torch.Tensor]:
    """Trilinear interpolation of voxel attributes at ``points``.

    ``coords`` (N, 3) integer voxels of a ``resolution``^3 grid over ``aabb``, ``attrs`` (N, C) the value at each
    voxel centre, ``points`` (M, 3). The eight voxels around a point are weighted trilinearly and the weights
    of the ones that exist are renormalised, as TRELLIS.2 does. A point with none of the eight gets, with
    ``fallback="nearest"``, the interpolation at the closest position inside its nearest voxel; with
    ``fallback=None`` it gets zeros.

    Returns ``(values (M, C), found (M,) bool)``; ``found`` is False where the fallback was used.
    """
    device = attrs.device
    lo = torch.tensor(aabb[0], dtype=torch.float32, device=device)
    size = torch.tensor(aabb[1], dtype=torch.float32, device=device) - lo
    keys, order = _keys(coords.to(device), resolution).sort()
    corners = _CORNERS.to(device)

    def interpolate(q: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        base = torch.floor(q - 0.5).long()
        values = torch.zeros(q.shape[0], attrs.shape[1], dtype=torch.float32, device=device)
        total = torch.zeros(q.shape[0], dtype=torch.float32, device=device)
        for corner in corners:
            cell = base + corner
            inside = ((cell >= 0) & (cell < resolution)).all(1)
            key = _keys(cell.clamp(0, resolution - 1), resolution)
            pos = torch.searchsorted(keys, key).clamp_(max=keys.numel() - 1)
            hit = inside & (keys[pos] == key)
            w = (1 - (q - cell - 0.5).abs()).prod(1) * hit
            values += w[:, None] * attrs[order[pos]].float()
            total += w
        return values / total.clamp(min=1e-12)[:, None], total > 0

    out = torch.zeros(points.shape[0], attrs.shape[1], dtype=torch.float32, device=device)
    found = torch.zeros(points.shape[0], dtype=torch.bool, device=device)
    for start in range(0, points.shape[0], chunk_size):
        q = (points[start:start + chunk_size].to(device, torch.float32) - lo) / size * resolution
        values, ok = interpolate(q)
        if fallback == "nearest" and not bool(ok.all()):
            miss = (~ok).nonzero().squeeze(1)
            voxel = coords.to(device)[_nearest_voxel(q[miss], coords)].float()
            values[miss] = interpolate(torch.minimum(torch.maximum(q[miss], voxel), voxel + 1))[0]
        elif fallback not in (None, "nearest"):
            raise ValueError(f"unknown fallback {fallback!r}")
        out[start:start + chunk_size], found[start:start + chunk_size] = values, ok
    return out, found


def _split_long_triangles(tri: torch.Tensor, max_edge: float) -> torch.Tensor:
    """Midpoint-subdivide (T, 3, 3) triangles until no edge is longer than ``max_edge``; the union is unchanged."""
    done = []
    while tri.shape[0]:
        longest = (tri - tri.roll(1, 1)).norm(dim=-1).max(1).values
        small = longest <= max_edge
        done.append(tri[small])
        big = tri[~small]
        if not big.shape[0]:
            break
        a, b, c = big[:, 0], big[:, 1], big[:, 2]
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        tri = torch.cat([torch.stack(t, 1) for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
    return torch.cat(done)


def _triangle_box_overlap(tri: torch.Tensor, centers: torch.Tensor, half: float) -> torch.Tensor:
    """Separating-axis test of triangles (M, 3, 3) against cubes of half side ``half`` at ``centers`` (M, 3).

    Tomas Akenine-Möller's ``triBoxOverlap``, with its arithmetic and its comparisons, so that touching counts as
    overlapping exactly as in Open3D."""
    v = (tri[:, 0] - centers, tri[:, 1] - centers, tri[:, 2] - centers)
    edges = (v[1] - v[0], v[2] - v[1], v[0] - v[2])
    ok = torch.ones(tri.shape[0], dtype=torch.bool, device=tri.device)
    X, Y, Z = 0, 1, 2
    # The nine edge-axis tests of the macros AXISTEST_*: for each edge, the two vertices each axis projects.
    pairs = {0: ((0, 2), (0, 2), (1, 2)), 1: ((0, 2), (0, 2), (0, 1)), 2: ((0, 1), (0, 1), (1, 2))}
    for k, e in enumerate(edges):
        fex, fey, fez = e[:, X].abs(), e[:, Y].abs(), e[:, Z].abs()
        px, py, pz = pairs[k]
        projections = (
            ([e[:, Z] * v[i][:, Y] - e[:, Y] * v[i][:, Z] for i in px], fez * half + fey * half),
            ([-e[:, Z] * v[i][:, X] + e[:, X] * v[i][:, Z] for i in py], fez * half + fex * half),
            ([e[:, Y] * v[i][:, X] - e[:, X] * v[i][:, Y] for i in pz], fey * half + fex * half),
        )
        for (pa, pb), rad in projections:
            ok &= ~((torch.minimum(pa, pb) > rad) | (torch.maximum(pa, pb) < -rad))
    v0, e0, e1 = v[0], edges[0], edges[1]
    for k in (X, Y, Z):
        lo = torch.minimum(torch.minimum(v[0][:, k], v[1][:, k]), v[2][:, k])
        hi = torch.maximum(torch.maximum(v[0][:, k], v[1][:, k]), v[2][:, k])
        ok &= ~((lo > half) | (hi < -half))
    normal = torch.cross(e0, e1, dim=-1)
    positive = normal > 0.0
    vmin = torch.where(positive, -half - v0, half - v0)
    vmax = torch.where(positive, half - v0, -half - v0)
    ok &= ~((normal * vmin).sum(-1) > 0.0) & ((normal * vmax).sum(-1) >= 0.0)
    return ok


def voxelize_surface(vertices: torch.Tensor, faces: torch.Tensor, resolution: int, max_edge: float = 4.0,
                     chunk_size: int = 1 << 22) -> torch.Tensor:
    """
    The voxels of a grid that a triangle mesh passes through.

    Voxel `(i, j, k)` is the cube `[i, i + 1] x [j, j + 1] x [k, k + 1]` in the units of `vertices`; it is kept when
    a triangle touches it, by the separating-axis test of Akenine-Möller that Open3D's
    `VoxelGrid.create_from_triangle_mesh_within_bounds` uses, in float64. Triangles longer than `max_edge` are
    split first; this keeps the candidate boxes small and changes the result only at exact ties.

    Args:
        vertices (`torch.Tensor` of shape `(num_vertices, 3)`):
            The vertices, in voxel units.
        faces (`torch.Tensor` of shape `(num_faces, 3)`):
            The triangles.
        resolution (`int`):
            The side of the grid. Voxels outside `[0, resolution)^3` are dropped.

    Returns:
        `torch.Tensor` of shape `(num_voxels, 3)`: The voxels, int32, sorted by `x`, then `y`, then `z`.
    """
    tri = _split_long_triangles(vertices.double().cpu()[faces.long().cpu()], max_edge)
    lo = torch.floor(tri.min(1).values).long()
    span = torch.round(tri.max(1).values - tri.min(1).values).long() + 2  # Open3D's candidate count per axis
    n = int(span.max()) if tri.shape[0] else 0
    g = torch.arange(n)
    offsets = torch.stack(torch.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    per = offsets.shape[0]
    found = []
    step = max(1, chunk_size // max(per, 1))
    for s in range(0, tri.shape[0], step):
        t, l, sp = tri[s:s + step], lo[s:s + step], span[s:s + step]
        cand = l[:, None, :] + offsets[None]  # (S, per, 3)
        valid = (offsets[None] < sp[:, None, :]).all(-1)
        rows, cols = valid.nonzero(as_tuple=True)
        idx = cand[rows, cols]
        hit = _triangle_box_overlap(t[rows], idx.double() + 0.5, 0.5)
        idx = idx[hit]
        inside = ((idx >= 0) & (idx < resolution)).all(1)
        found.append(idx[inside])
    if not found:
        return torch.zeros(0, 3, dtype=torch.int32)
    return torch.unique(torch.cat(found), dim=0).int()
