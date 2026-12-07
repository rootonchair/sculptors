"""SDFGrid: signed distance samples on a regular lattice, dense or sparse."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class SDFGrid:
    """
    Signed distances at the points of a lattice, negative inside.

    Lattice point `(i, j, k)` sits at `bounds[0] + (i, j, k) / (resolution - 1) * (bounds[1] - bounds[0])`. A
    grid is dense or sparse: a sparse grid holds only the points near the surface.

    Args:
        values (`torch.Tensor`):
            The signed distances: of shape `(resolution, resolution, resolution)` for a dense grid, `(N,)` for
            a sparse one.
        resolution (`int`):
            The number of lattice points per axis.
        bounds (`torch.Tensor` of shape `(2, 3)`):
            The minimum and the maximum corner of the lattice.
        coords (`torch.Tensor` of shape `(N, 3)`, *optional*):
            The integer lattice indices of the values of a sparse grid. `None` for a dense grid.
    """

    values: torch.Tensor
    resolution: int
    bounds: torch.Tensor  # (2, 3)
    coords: Optional[torch.Tensor] = None

    def __post_init__(self):
        self.bounds = torch.as_tensor(self.bounds, dtype=torch.float32).reshape(2, 3)
        if self.coords is None and tuple(self.values.shape) != (self.resolution,) * 3:
            raise ValueError(f"dense SDFGrid values must be ({self.resolution},)*3, got {tuple(self.values.shape)}")
        if self.coords is not None:
            self.coords = self.coords.long()
            if self.coords.shape[0] != self.values.shape[0]:
                raise ValueError("coords and values must have the same length")

    @property
    def is_sparse(self) -> bool:
        return self.coords is not None

    @property
    def device(self) -> torch.device:
        return self.values.device

    @property
    def voxel_size(self) -> torch.Tensor:
        return (self.bounds[1] - self.bounds[0]) / (self.resolution - 1)

    def to(self, device) -> "SDFGrid":
        return SDFGrid(
            self.values.to(device), self.resolution, self.bounds, None if self.coords is None else self.coords.to(device)
        )

    def to_dense(self, fill: float = float("nan")) -> "SDFGrid":
        """Dense copy; lattice points outside the stored band get ``fill``."""
        if not self.is_sparse:
            return self
        r = self.resolution
        dense = torch.full((r, r, r), fill, dtype=self.values.dtype, device=self.device)
        dense[self.coords[:, 0], self.coords[:, 1], self.coords[:, 2]] = self.values
        return SDFGrid(dense, r, self.bounds)

    def to_dict(self):
        d = {"values": self.values.cpu().numpy(), "resolution": self.resolution, "bounds": self.bounds.numpy()}
        if self.is_sparse:
            d["coords"] = self.coords.cpu().numpy()
        return d

    @classmethod
    def from_dict(cls, d) -> "SDFGrid":
        coords = torch.as_tensor(d["coords"]) if "coords" in d else None
        return cls(torch.as_tensor(d["values"]), int(d["resolution"]), torch.as_tensor(d["bounds"]), coords)

    def __repr__(self) -> str:
        kind = f"sparse, n={self.values.shape[0]}" if self.is_sparse else "dense"
        return f"SDFGrid(resolution={self.resolution}, {kind})"
