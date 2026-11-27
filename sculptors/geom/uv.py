"""UV unwrapping: xatlas when installed, a per-triangle atlas otherwise."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch

from ..core.mesh import Mesh


def _unwrap_xatlas(mesh: Mesh) -> Mesh:
    import xatlas

    v = mesh.vertices.cpu().numpy().astype(np.float32)
    f = mesh.faces.cpu().numpy().astype(np.uint32)
    vmapping, indices, uvs = xatlas.parametrize(v, f)
    index = torch.as_tensor(vmapping.astype(np.int64))
    out = mesh.to("cpu").select_vertices(index, torch.as_tensor(indices.astype(np.int64)))
    out.uvs = torch.as_tensor(uvs, dtype=torch.float32)
    return out


def _unwrap_per_triangle(mesh: Mesh, margin: float = 0.08) -> Mesh:
    """Every triangle gets its own half of a grid cell: overlap-free, but with a seam on every edge."""
    nf = mesh.num_faces
    n = max(1, math.ceil(math.sqrt(nf / 2)))
    fi = torch.arange(nf)
    cell, upper = fi // 2, (fi % 2).bool()
    origin = torch.stack([cell % n, cell // n], -1).float()
    m = margin
    lower_tri = torch.tensor([[m, m], [1 - 2 * m, m], [m, 1 - 2 * m]])
    upper_tri = torch.tensor([[1 - m, 1 - m], [2 * m, 1 - m], [1 - m, 2 * m]])
    local = torch.where(upper[:, None, None], upper_tri[None], lower_tri[None])
    uvs = ((origin[:, None, :] + local) / n).reshape(-1, 2)
    out = mesh.to("cpu").select_vertices(mesh.faces.cpu().reshape(-1), torch.arange(nf * 3).reshape(-1, 3))
    out.uvs = uvs
    return out


def uv_unwrap(mesh: Mesh, method: Optional[str] = None) -> Mesh:
    """Return a mesh with ``uvs`` in [0, 1]. Vertices are duplicated along seams.

    ``method``: ``"xatlas"``, ``"per_triangle"`` or None for xatlas when installed.
    """
    if method is None:
        try:
            import xatlas  # noqa: F401

            method = "xatlas"
        except ImportError:
            method = "per_triangle"
    if method == "xatlas":
        return _unwrap_xatlas(mesh).to(mesh.device)
    if method == "per_triangle":
        return _unwrap_per_triangle(mesh).to(mesh.device)
    raise ValueError(f"unknown UV method {method!r}")
