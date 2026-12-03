"""Surface extraction from an SDFGrid.

The default is surface nets (a table-free dual method) in pure PyTorch: one
vertex per lattice cell the surface crosses, one quad per sign-changing lattice
edge. It runs on the sparse band directly, so 512^3+ grids never go dense.
Marching Cubes is available through scikit-image when it is installed.
"""

from __future__ import annotations

from typing import Tuple

import torch

from ..utils.mesh import Mesh
from ..utils.sdf import SDFGrid

_CORNERS = torch.tensor([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]])
_EDGES = torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]])


class _Lookup:
    """searchsorted index over integer (N, 3) lattice coords."""

    def __init__(self, coords: torch.Tensor, resolution: int):
        self.r = resolution
        self.keys, self.order = torch.sort(self.key(coords))

    def key(self, c: torch.Tensor) -> torch.Tensor:
        c = c.long()
        return (c[..., 0] * self.r + c[..., 1]) * self.r + c[..., 2]

    def __call__(self, q: torch.Tensor) -> torch.Tensor:
        inside = ((q >= 0) & (q < self.r)).all(-1)
        if self.keys.numel() == 0:
            return torch.full(q.shape[:-1], -1, dtype=torch.long, device=q.device)
        qk = self.key(q).contiguous()
        pos = torch.searchsorted(self.keys, qk).clamp_(max=self.keys.numel() - 1)
        return torch.where(inside & (self.keys[pos] == qk), self.order[pos], torch.full_like(pos, -1))


def _band_coords(values: torch.Tensor, level: float) -> torch.Tensor:
    """Lattice points of a dense grid that have an opposite-sign point in their 3^3 neighbourhood."""
    neg = (values < level).float()[None, None]
    pool = torch.nn.functional.max_pool3d
    has_neg = pool(neg, 3, 1, 1) > 0
    has_pos = pool(1 - neg, 3, 1, 1) > 0
    return (has_neg & has_pos)[0, 0].nonzero()


def surface_nets(coords: torch.Tensor, values: torch.Tensor, resolution: int, level: float = 0.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """Vertices (in lattice units) and quads (Q, 4) of the ``level`` set.

    Only cells whose eight corners are all present in ``coords`` produce geometry,
    so a narrow band is enough. Quads wind counter-clockwise seen from outside
    (the positive side).
    """
    device = coords.device
    coords = coords.long()
    values = values.float() - level
    corners, edges = _CORNERS.to(device), _EDGES.to(device)
    lut = _Lookup(coords, resolution)

    # Active cells: all eight corners known, and not all on one side.
    idx8 = lut(coords[:, None, :] + corners[None])  # (N, 8)
    known = (idx8 >= 0).all(1)
    cell_coords, idx8 = coords[known], idx8[known]
    v8 = values[idx8]
    inside = v8 < 0
    active = inside.any(1) & ~inside.all(1)
    cell_coords, v8, inside = cell_coords[active], v8[active], inside[active]

    # One vertex per cell: the mean of its edge crossings.
    v0, v1 = v8[:, edges[:, 0]], v8[:, edges[:, 1]]
    cross = inside[:, edges[:, 0]] != inside[:, edges[:, 1]]
    t = (v0 / (v0 - v1).masked_fill(~cross, 1.0)).clamp(0, 1)
    p0, p1 = corners[edges[:, 0]].float(), corners[edges[:, 1]].float()
    pts = p0[None] + t[..., None] * (p1 - p0)[None]
    verts = cell_coords.float() + (pts * cross[..., None]).sum(1) / cross.sum(1, keepdim=True).clamp(min=1)

    # One quad per sign-changing lattice edge, joining the four cells around it.
    cell_lut = _Lookup(cell_coords, resolution)
    quads = []
    for a in range(3):
        u, w = (a + 1) % 3, (a + 2) % 3
        step = torch.zeros(3, dtype=torch.long, device=device)
        step[a] = 1
        nb = lut(coords + step)
        has = nb >= 0
        s0, s1 = values[has] < 0, values[nb[has]] < 0
        change = s0 != s1
        p, s0 = coords[has][change], s0[change]
        du = torch.zeros(3, dtype=torch.long, device=device)
        dw = torch.zeros(3, dtype=torch.long, device=device)
        du[u], dw[w] = 1, 1
        q = torch.stack([cell_lut(p), cell_lut(p - du), cell_lut(p - du - dw), cell_lut(p - dw)], 1)
        ok = (q >= 0).all(1)
        q, s0 = q[ok], s0[ok]
        quads.append(torch.where(s0[:, None], q, q.flip(1)))
    return verts, torch.cat(quads) if quads else torch.zeros(0, 4, dtype=torch.long, device=device)


def extract_surface(sdf: SDFGrid, level: float = 0.0, method: str = "surface_nets", return_quads: bool = False):
    """
    Turn a signed distance grid into a mesh, in the coordinates of the grid's `bounds`.

    Args:
        sdf (`SDFGrid`):
            The grid, dense or sparse.
        level (`float`, *optional*, defaults to 0.0):
            The value of the surface to extract.
        method (`str`, *optional*, defaults to `"surface_nets"`):
            `"surface_nets"` is written in PyTorch and takes dense and sparse grids. `"marching_cubes"` uses
            scikit-image and takes dense grids only.
        return_quads (`bool`, *optional*, defaults to `False`):
            Also return the quads surface nets produced, before they are split into triangles.

    Returns:
        [`Mesh`], or a tuple of the mesh and a tensor of shape `(num_quads, 4)` with `return_quads=True`.
    """
    scale, origin = sdf.voxel_size.to(sdf.device), sdf.bounds[0].to(sdf.device)
    if method == "marching_cubes":
        try:
            from skimage.measure import marching_cubes
        except ImportError as e:  # pragma: no cover
            raise ImportError("method='marching_cubes' needs scikit-image; use 'surface_nets' or pip install scikit-image") from e
        dense = sdf.to_dense(fill=float("inf")).values.float().cpu().numpy()
        v, f, _, _ = marching_cubes(dense, level=level)
        return Mesh(torch.as_tensor(v.copy()) * scale.cpu() + origin.cpu(), torch.as_tensor(f.astype("int64")))
    if method != "surface_nets":
        raise ValueError(f"unknown method {method!r}")
    if sdf.is_sparse:
        coords, values = sdf.coords, sdf.values
    else:
        coords = _band_coords(sdf.values, level)
        values = sdf.values[coords[:, 0], coords[:, 1], coords[:, 2]]
    verts, quads = surface_nets(coords, values, sdf.resolution, level)
    tris = torch.cat([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    mesh = Mesh(verts * scale + origin, tris)
    if tris.numel():
        used, inv = torch.unique(tris, return_inverse=True)
        remap = torch.full((verts.shape[0],), -1, dtype=torch.long, device=verts.device)
        remap[used] = torch.arange(used.numel(), device=verts.device)
        mesh, quads = Mesh(mesh.vertices[used], inv.reshape(-1, 3)), remap[quads]
    return (mesh, quads) if return_quads else mesh
