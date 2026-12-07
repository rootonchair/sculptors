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
