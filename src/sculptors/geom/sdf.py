"""Mesh -> sparse SDF band, watertighting, and unit-cube normalisation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch

from ..utils.mesh import Mesh
from ..utils.sdf import SDFGrid


@dataclass
class NormalizationTransform:
    """``normalized = (x - center) * scale``; ``undo`` maps results back."""

    center: torch.Tensor
    scale: float

    def apply(self, mesh: Mesh) -> Mesh:
        return mesh.transformed(self.scale, -self.center.to(mesh.device) * self.scale)

    def undo(self, mesh: Mesh) -> Mesh:
        return mesh.transformed(1.0 / self.scale, self.center.to(mesh.device))


def normalize_to_unit_cube(mesh: Mesh, half_extent: float = 0.5, padding: float = 0.0) -> Tuple[Mesh, NormalizationTransform]:
    """Centre the mesh and scale its longest side to ``2 * (half_extent - padding)``."""
    lo, hi = mesh.bounds
    center = (lo + hi) / 2
    size = float((hi - lo).max().clamp(min=1e-12))
    tf = NormalizationTransform(center.cpu(), 2 * (half_extent - padding) / size)
    return tf.apply(mesh), tf


def closest_point_on_triangle(p: torch.Tensor, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Closest point to ``p`` on triangle ``abc`` (all (..., 3)); Ericson, Real-Time Collision Detection 5.1.5."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
    bp = p - b
    d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
    cp = p - c
    d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)
    vc, vb, va = d1 * d4 - d3 * d2, d5 * d2 - d1 * d6, d3 * d6 - d5 * d4
    eps = 1e-20
    safe = lambda x: torch.where(x.abs() < eps, torch.full_like(x, eps), x)
    denom = 1.0 / safe(va + vb + vc)
    res = a + ab * (vb * denom)[..., None] + ac * (vc * denom)[..., None]  # face interior
    # Regions are applied from lowest to highest priority.
    w = (d4 - d3) / safe((d4 - d3) + (d5 - d6))
    res = torch.where(((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0))[..., None], b + (c - b) * w[..., None], res)
    w = d2 / safe(d2 - d6)
    res = torch.where(((vb <= 0) & (d2 >= 0) & (d6 <= 0))[..., None], a + ac * w[..., None], res)
    res = torch.where(((d6 >= 0) & (d5 <= d6))[..., None], c, res)
    v = d1 / safe(d1 - d3)
    res = torch.where(((vc <= 0) & (d1 >= 0) & (d3 <= 0))[..., None], a + ab * v[..., None], res)
    res = torch.where(((d3 >= 0) & (d4 <= d3))[..., None], b, res)
    res = torch.where(((d1 <= 0) & (d2 <= 0))[..., None], a, res)
    return res


def closest_point_on_mesh(mesh: Mesh, points: torch.Tensor, k: int = 2, max_incident: int = 12, chunk: int = 400_000,
                          cache: Optional[dict] = None, return_faces: bool = False):
    """For every point (M, 3), the closest point of ``mesh``'s surface among the triangles around its ``k`` nearest
    vertices (at most ``max_incident`` triangles per vertex).

    Exact when the closest triangle touches one of those vertices, which holds for points near a mesh whose
    triangles are small against the distance between its sheets; a KD-tree over the vertices is all it builds,
    so it works on meshes of tens of millions of triangles. Vertices no triangle uses are ignored.
    ``cache``: a dict that keeps the tree between calls on the same mesh.
    ``return_faces``: also return, for every point, the index (M,) of the triangle its closest point lies on.
    """
    from scipy.spatial import cKDTree

    device = points.device
    verts, faces = mesh.vertices.to(device).float(), mesh.faces.to(device).long()
    if cache is None or "tree" not in cache:
        corner = faces.reshape(-1)
        order = torch.argsort(corner, stable=True)
        owner = corner[order]
        used, counts = torch.unique_consecutive(owner, return_counts=True)
        rank = torch.arange(owner.numel(), device=device) - torch.repeat_interleave(torch.cumsum(counts, 0) - counts, counts)
        keep = rank < max_incident
        slot = torch.full((used.numel(), max_incident), -1, dtype=torch.long, device=device)  # row per used vertex
        slot[torch.repeat_interleave(torch.arange(used.numel(), device=device), counts)[keep], rank[keep]] = (order // 3)[keep]
        built = {"tree": cKDTree(verts[used].cpu().numpy()), "slot": slot}
        if cache is not None:
            cache.update(built)
    else:
        built = cache
    tree, slot = built["tree"], built["slot"].to(device)
    k = min(k, slot.shape[0])
    near = tree.query(points.cpu().numpy(), k=k, workers=-1)[1]
    near = torch.as_tensor(near, device=device).reshape(points.shape[0], k)
    out = torch.empty(points.shape[0], 3, device=device)
    on_face = torch.empty(points.shape[0], dtype=torch.long, device=device)
    for start in range(0, points.shape[0], chunk):
        p = points[start:start + chunk].float()
        cand = slot[near[start:start + chunk]].reshape(p.shape[0], -1)  # (S, k * max_incident) triangle ids or -1
        tri = verts[faces[cand.clamp(min=0)]]
        closest = closest_point_on_triangle(p[:, None, :], tri[:, :, 0], tri[:, :, 1], tri[:, :, 2])
        dist = (closest - p[:, None, :]).norm(dim=-1).masked_fill(cand < 0, float("inf"))
        rows, best = torch.arange(p.shape[0], device=device), dist.argmin(1)
        out[start:start + chunk] = closest[rows, best]
        on_face[start:start + chunk] = cand[rows, best]
    return (out, on_face) if return_faces else out


def _triangle_samples(tri: torch.Tensor, spacing: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """Barycentric lattice points on every triangle, at most ``spacing`` apart. Returns points and triangle ids."""
    edges = torch.stack([tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 1], tri[:, 0] - tri[:, 2]], 1).norm(dim=-1)
    n = torch.ceil(edges.max(1).values / spacing).clamp(min=1).long()
    pts, ids = [], []
    for level in torch.unique(n).tolist():
        sel = (n == level).nonzero().squeeze(1)
        i, j = torch.meshgrid(torch.arange(level + 1), torch.arange(level + 1), indexing="ij")
        keep = (i + j) <= level
        u, v = (i[keep].float() / level).to(tri.device), (j[keep].float() / level).to(tri.device)
        bary = torch.stack([1 - u - v, u, v], -1)  # (S, 3)
        pts.append(torch.einsum("sk,tkd->tsd", bary, tri[sel]).reshape(-1, 3))
        ids.append(sel[:, None].expand(-1, bary.shape[0]).reshape(-1))
    return torch.cat(pts), torch.cat(ids)


def unsigned_distance_band(
    mesh: Mesh, resolution: int, bounds: torch.Tensor, band_voxels: float = 3.0, k: int = 8, chunk: int = 2_000_000
) -> torch.Tensor:
    """Dense (R, R, R) unsigned distance near the surface, ``inf`` beyond the band.

    Triangles are sampled every 0.7 voxel; each lattice point near the surface
    takes its ``k`` nearest samples from a KD-tree and keeps the smallest exact
    point-triangle distance over their triangles. The result is exact whenever
    the true nearest triangle owns one of those ``k`` samples.
    """
    from scipy.spatial import cKDTree

    r = resolution
    device = mesh.device
    lo = bounds[0].to(device)
    h = ((bounds[1] - bounds[0]) / (r - 1)).to(device)  # voxel size per axis
    tri = (mesh.vertices[mesh.faces] - lo) / h  # lattice units
    pts, ids = _triangle_samples(tri, spacing=0.7)

    # Candidate lattice points: everything within the band of a sample (separable dilation).
    base = torch.round(pts).long().clamp(0, r - 1)
    occ = torch.zeros(1, 1, r, r, r, device=device)
    occ[0, 0, base[:, 0], base[:, 1], base[:, 2]] = 1.0
    rad = int(np.ceil(band_voxels)) + 1
    for axis in range(3):
        kernel, pad = [1, 1, 1], [0, 0, 0]
        kernel[axis], pad[axis] = 2 * rad + 1, rad
        occ = torch.nn.functional.max_pool3d(occ, kernel, 1, pad)
    cand = (occ[0, 0] > 0).nonzero()

    k = min(k, pts.shape[0])
    _, nn = cKDTree(pts.cpu().numpy()).query(cand.float().cpu().numpy(), k=k, distance_upper_bound=band_voxels + 1.0, workers=-1)
    nn = torch.as_tensor(nn, device=device).reshape(cand.shape[0], k)
    found = nn < pts.shape[0]
    nn = nn.clamp(max=pts.shape[0] - 1)

    udf = torch.full((r**3,), float("inf"), device=device)
    hmean = float(h.mean())
    step = max(1, chunk // k)
    for i in range(0, cand.shape[0], step):
        g = cand[i : i + step].float()[:, None, :]  # (S, 1, 3)
        t = tri[ids[nn[i : i + step]]]  # (S, k, 3, 3)
        d = (g - closest_point_on_triangle(g, t[..., 0, :], t[..., 1, :], t[..., 2, :])).norm(dim=-1)
        d = d.masked_fill(~found[i : i + step], float("inf")).min(1).values
        ok = d <= band_voxels
        c = cand[i : i + step][ok]
        udf[(c[:, 0] * r + c[:, 1]) * r + c[:, 2]] = d[ok] * hmean
    return udf.view(r, r, r)


def mesh_to_sdf(
    mesh: Mesh,
    resolution: int = 256,
    bounds: Optional[torch.Tensor] = None,
    band_voxels: float = 3.0,
    shell_voxels: float = 0.87,
) -> SDFGrid:
    """Sparse signed-distance band of any triangle soup, closed or not.

    Sign comes from a flood fill: lattice points within ``shell_voxels`` of the
    surface form a shell, everything connected to the grid border outside it is
    exterior, the rest is interior. The zero level set is therefore the mesh
    offset outwards by ``shell_voxels`` voxels: closed meshes stay solid, open
    sheets become thin watertight solids. This mirrors the remesh step that
    SDF-based retopology models apply to their input.

    Values are ``distance - shell`` outside and inside the shell and
    ``-distance`` in the interior, so the field has the right zero level set
    but steps by ``shell`` at the inner shell boundary.
    """
    from scipy import ndimage

    if bounds is None:
        lo, hi = mesh.bounds
        center, half = (lo + hi) / 2, float((hi - lo).max()) / 2
        half *= 1 + 2 * (band_voxels + 2) / resolution  # room for the band on every side
        bounds = torch.stack([center - half, center + half])
    bounds = torch.as_tensor(bounds, dtype=torch.float32).cpu()
    udf = unsigned_distance_band(mesh, resolution, bounds, band_voxels)
    h = float(((bounds[1] - bounds[0]) / (resolution - 1)).mean())
    shell = shell_voxels * h
    occupied = (udf < shell).cpu().numpy()
    labels, _ = ndimage.label(~occupied)
    border = np.concatenate([labels[i].ravel() for i in (np.s_[0], np.s_[-1], np.s_[:, 0], np.s_[:, -1], np.s_[:, :, 0], np.s_[:, :, -1])])
    exterior = np.isin(labels, np.setdiff1d(np.unique(border), [0]))
    interior = torch.as_tensor(~exterior & ~occupied, device=udf.device)
    sdf = torch.where(interior, -udf, udf - shell)
    coords = torch.isfinite(udf).nonzero()
    return SDFGrid(sdf[coords[:, 0], coords[:, 1], coords[:, 2]], resolution, bounds, coords)


def watertight(mesh: Mesh, resolution: int = 256) -> Mesh:
    """
    Rebuild a mesh as a closed surface, through a flood-filled signed distance field (see `mesh_to_sdf`).

    The result is the input offset outwards by a little under one grid cell: closed meshes stay solid, and open
    sheets become thin solids.

    Args:
        mesh ([`Mesh`]):
            Any triangle mesh, closed or not.
        resolution (`int`, *optional*, defaults to 256):
            The number of lattice points per axis of the field. Detail finer than a cell is lost.

    Returns:
        [`Mesh`]: A watertight mesh at the scale and position of the input, without attributes.
    """
    from .extract import extract_surface

    return extract_surface(mesh_to_sdf(mesh, resolution))


def lathe_rebuild(mesh: Mesh, axis: int = 1, segments: int = 48, rings: int = 48, quantile: float = 0.98) -> Mesh:
    """Rebuild a round prop as a clean surface of revolution around ``axis``.

    The radius profile is the ``quantile`` radial distance of the vertices in
    each of ``rings`` slices along the axis; the result is a capped, closed mesh.
    """
    v = mesh.vertices.cpu()
    u, w = (axis + 1) % 3, (axis + 2) % 3
    cu, cw = (v[:, u].min() + v[:, u].max()) / 2, (v[:, w].min() + v[:, w].max()) / 2
    radial = torch.sqrt((v[:, u] - cu) ** 2 + (v[:, w] - cw) ** 2)
    lo, hi = v[:, axis].min(), v[:, axis].max()
    bins = ((v[:, axis] - lo) / (hi - lo).clamp(min=1e-12) * rings).long().clamp(max=rings - 1)
    profile = torch.zeros(rings)
    for i in range(rings):
        sel = radial[bins == i]
        profile[i] = torch.quantile(sel, quantile) if sel.numel() else float("nan")
    known = ~torch.isnan(profile)
    idx = torch.arange(rings, dtype=torch.float32)
    profile = torch.as_tensor(np.interp(idx.numpy(), idx[known].numpy(), profile[known].numpy()), dtype=torch.float32)
    heights = lo + (idx + 0.5) / rings * (hi - lo)
    ang = torch.arange(segments, dtype=torch.float32) * (2 * np.pi / segments)
    ring = torch.zeros(rings, segments, 3)
    ring[..., axis] = heights[:, None]
    ring[..., u] = cu + profile[:, None] * torch.cos(ang)[None]
    ring[..., w] = cw + profile[:, None] * torch.sin(ang)[None]
    bottom, top = torch.zeros(3), torch.zeros(3)
    bottom[axis], bottom[u], bottom[w] = lo, cu, cw
    top[axis], top[u], top[w] = hi, cu, cw
    verts = torch.cat([ring.reshape(-1, 3), bottom[None], top[None]])
    i, j = torch.meshgrid(torch.arange(rings - 1), torch.arange(segments), indexing="ij")
    a, b = (i * segments + j).reshape(-1), (i * segments + (j + 1) % segments).reshape(-1)
    c, d = a + segments, b + segments
    j = torch.arange(segments)
    jn = (j + 1) % segments
    nb, nt = rings * segments, rings * segments + 1
    last = (rings - 1) * segments
    faces = torch.cat([
        torch.stack([a, c, b], 1), torch.stack([b, c, d], 1),
        torch.stack([torch.full_like(j, nb), j, jn], 1),
        torch.stack([torch.full_like(j, nt), last + jn, last + j], 1),
    ])
    return Mesh(verts, faces)
