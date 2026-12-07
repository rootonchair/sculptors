"""SparseTensor: the one sparse voxel format.

``coords`` int32 (N, 4) = [batch, x, y, z], ``feats`` (N, C), a cubic ``resolution``
and a cached sorted coordinate key used for every neighbour lookup.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch


def coord_key(coords: torch.Tensor, resolution: int) -> torch.Tensor:
    """Injective int64 key of [batch, x, y, z] rows for a given resolution."""
    c = coords.long()
    return ((c[:, 0] * resolution + c[:, 1]) * resolution + c[:, 2]) * resolution + c[:, 3]


class SparseTensor:
    def __init__(
        self,
        coords: torch.Tensor,
        feats: torch.Tensor,
        resolution: int,
        batch_size: Optional[int] = None,
        _cache: Optional[Dict] = None,
    ):
        if coords.ndim != 2 or coords.shape[1] != 4:
            raise ValueError(f"coords must be (N, 4) [batch, x, y, z], got {tuple(coords.shape)}")
        if feats.shape[0] != coords.shape[0]:
            raise ValueError("coords and feats must have the same number of rows")
        self.coords = coords.to(torch.int32)
        self.feats = feats
        self.resolution = int(resolution)
        if batch_size is None:
            batch_size = int(coords[:, 0].max().item()) + 1 if coords.shape[0] else 1
        self.batch_size = batch_size
        # Coordinate-only data (sorted keys, neighbour maps). Shared between tensors
        # that have the same coords, so a conv stack builds each map once.
        self._cache: Dict = {} if _cache is None else _cache

    # -- construction -------------------------------------------------------
    @classmethod
    def from_dense(cls, dense: torch.Tensor, mask: Optional[torch.Tensor] = None) -> "SparseTensor":
        """``dense`` (B, C, R, R, R); active where ``mask`` (B, R, R, R) is true (default: any non-zero)."""
        if mask is None:
            mask = dense.abs().sum(1) > 0
        coords = mask.nonzero()
        feats = dense[coords[:, 0], :, coords[:, 1], coords[:, 2], coords[:, 3]]
        return cls(coords, feats, dense.shape[-1], dense.shape[0])

    @classmethod
    def from_layout(cls, coords: torch.Tensor, feats: torch.Tensor, resolution: int, order: str = "bxyz"):
        """Build from another library's index layout, e.g. ``order="bzyx"`` for spconv indices."""
        perm = ["bxyz".index(ch) for ch in order]
        inv = [perm.index(i) for i in range(4)]
        return cls(coords[:, inv], feats, resolution)

    def to_layout(self, order: str = "bzyx") -> Tuple[torch.Tensor, torch.Tensor]:
        return self.coords[:, ["bxyz".index(ch) for ch in order]], self.feats

    # -- basic API ------------------------------------------------------------
    @property
    def device(self) -> torch.device:
        return self.feats.device

    @property
    def dtype(self) -> torch.dtype:
        return self.feats.dtype

    @property
    def shape(self) -> Tuple[int, int]:
        return tuple(self.feats.shape)

    def __len__(self) -> int:
        return self.coords.shape[0]

    def replace(self, feats: torch.Tensor) -> "SparseTensor":
        """Same coords (and cache), new features."""
        return SparseTensor(self.coords, feats, self.resolution, self.batch_size, self._cache)

    def to(self, *args, **kwargs) -> "SparseTensor":
        feats = self.feats.to(*args, **kwargs)
        coords = self.coords.to(feats.device)
        same = coords.device == self.coords.device
        return SparseTensor(coords, feats, self.resolution, self.batch_size, self._cache if same else None)

    def dense(self, fill: float = 0.0) -> torch.Tensor:
        """(B, C, R, R, R) dense tensor."""
        r, c = self.resolution, self.coords.long()
        out = self.feats.new_full((self.batch_size, self.feats.shape[1], r, r, r), fill)
        out[c[:, 0], :, c[:, 1], c[:, 2], c[:, 3]] = self.feats
        return out

    def batch_counts(self) -> torch.Tensor:
        return torch.bincount(self.coords[:, 0].long(), minlength=self.batch_size)

    # -- coordinate hash ------------------------------------------------------
    def sorted_keys(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if "keys" not in self._cache:
            self._cache["keys"] = torch.sort(coord_key(self.coords, self.resolution))
        k = self._cache["keys"]
        return k[0], k[1]

    def lookup(self, query: torch.Tensor) -> torch.Tensor:
        """Row index of each [batch, x, y, z] in ``query``, or -1 when it is not active."""
        r = self.resolution
        q = query.long()
        inside = ((q[:, 1:] >= 0) & (q[:, 1:] < r)).all(1)
        keys, order = self.sorted_keys()
        if keys.numel() == 0:
            return torch.full((q.shape[0],), -1, dtype=torch.long, device=q.device)
        qk = coord_key(q, r).contiguous()
        pos = torch.searchsorted(keys, qk).clamp_(max=keys.numel() - 1)
        found = inside & (keys[pos] == qk)
        return torch.where(found, order[pos], torch.full_like(pos, -1))

    def __repr__(self) -> str:
        return f"SparseTensor(n={len(self)}, channels={self.feats.shape[1]}, resolution={self.resolution}, batch_size={self.batch_size})"
