"""Flexible dual grid -> triangle mesh.

Every occupied voxel holds one vertex (anywhere in or slightly outside the voxel) and three flags,
one per axis, saying that the surface crosses the voxel's edge along that axis at its low corner.
Each crossed edge joins the vertices of the four voxels around it into a quad. Port of
``flexible_dual_grid_to_mesh`` from the O-Voxel code of https://github.com/microsoft/TRELLIS.2 (MIT),
with a sorted-key lookup in place of its CUDA hash map.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch

# For an edge along x, y, z: the four voxels sharing it, as offsets from the voxel that owns the edge.
_EDGE_NEIGHBOURS = torch.tensor([
    [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]],
    [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]],
    [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]],
])
_SPLIT_02 = torch.tensor([0, 1, 2, 0, 2, 3])
_SPLIT_13 = torch.tensor([0, 1, 3, 3, 1, 2])


def flexible_dual_grid_to_mesh(coords: torch.Tensor, dual_vertices: torch.Tensor, intersected: torch.Tensor,
                               split_weight: Optional[torch.Tensor], grid_size: int,
                               aabb: Sequence[Sequence[float]] = ((-0.5, -0.5, -0.5), (0.5, 0.5, 0.5))
                               ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Vertices (N, 3) and triangles (F, 3).

    Args:
        coords: (N, 3) integer voxel coordinates.
        dual_vertices: (N, 3) vertex position inside each voxel, in voxel units (0 to 1 is inside).
        intersected: (N, 3) bool, the crossed edges of each voxel.
        split_weight: (N, 1) positive weights choosing each quad's diagonal (the one whose two ends
            have the larger weight product), or None to choose the flatter split.
        grid_size: voxels per axis; ``aabb`` is the box the grid spans.

    A crossed edge whose four voxels are not all occupied produces no quad.
    """
    device = coords.device
    lo, hi = torch.tensor(aabb[0], dtype=torch.float32, device=device), torch.tensor(aabb[1], dtype=torch.float32, device=device)
    vertices = (coords.float() + dual_vertices.float()) * ((hi - lo) / grid_size) + lo
    c = coords.long()
    keys, order = torch.sort((c[:, 0] * grid_size + c[:, 1]) * grid_size + c[:, 2])
    owner, axis = intersected.nonzero().unbind(1)
    around = c[owner][:, None] + _EDGE_NEIGHBOURS.to(device)[axis]  # (M, 4, 3)
    inside = ((around >= 0) & (around < grid_size)).all(-1)
    query = (around[..., 0] * grid_size + around[..., 1]) * grid_size + around[..., 2]
    pos = torch.searchsorted(keys, query.reshape(-1)).clamp_(max=max(keys.numel() - 1, 0)).reshape(query.shape)
    found = inside & (keys[pos] == query) if keys.numel() else torch.zeros_like(inside)
    quads = order[pos][found.all(1)]  # (L, 4) vertex indices
    if split_weight is None:
        def flatness(split):
            t = vertices[quads[:, split]].reshape(-1, 2, 3, 3)
            n = torch.cross(t[:, :, 1] - t[:, :, 0], t[:, :, 2] - t[:, :, 0], dim=-1)
            return (n[:, 0] * n[:, 1]).sum(-1).abs()

        use_02 = flatness(_SPLIT_02.to(device)) > flatness(_SPLIT_13.to(device))
    else:
        w = split_weight.reshape(-1)[quads]
        use_02 = w[:, 0] * w[:, 2] > w[:, 1] * w[:, 3]
    faces = torch.where(use_02[:, None], quads[:, _SPLIT_02.to(device)], quads[:, _SPLIT_13.to(device)]).reshape(-1, 3)
    return vertices, faces
