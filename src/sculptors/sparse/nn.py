"""nn.Module wrappers over the sparse ops. Parameters only; the math lives in ``ops``."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn

from . import ops
from .tensor import SparseTensor


class SparseConv3d(nn.Module):
    """Submanifold conv when ``stride == 1``, strided (downsampling) conv otherwise."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1,
                 padding: Optional[int] = None, dilation: int = 1, bias: bool = True):
        super().__init__()
        self.kernel_size, self.stride, self.padding, self.dilation = kernel_size, stride, padding, dilation
        self.weight = nn.Parameter(torch.empty(kernel_size**3, in_channels, out_channels))
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        bound = 1 / math.sqrt(in_channels * kernel_size**3)
        nn.init.uniform_(self.weight, -bound, bound)

    def forward(self, x: SparseTensor) -> SparseTensor:
        return ops.sparse_conv3d(x, self.weight, self.bias, self.kernel_size, self.stride, self.padding, self.dilation)

    @torch.no_grad()
    def load_dense_weight(self, weight: torch.Tensor) -> None:
        """Copy a ``torch.nn.Conv3d`` weight (C_out, C_in, kx, ky, kz)."""
        self.weight.copy_(weight.permute(2, 3, 4, 1, 0).reshape(self.weight.shape))


class SparseLinear(nn.Linear):
    def forward(self, x: SparseTensor) -> SparseTensor:  # type: ignore[override]
        return x.replace(super().forward(x.feats))


class SparseLayerNorm(nn.LayerNorm):
    def forward(self, x: SparseTensor) -> SparseTensor:  # type: ignore[override]
        return x.replace(super().forward(x.feats.float()).to(x.dtype))


class SparseGroupNorm(nn.Module):
    """GroupNorm with statistics taken over the active voxels of each batch item."""

    def __init__(self, num_groups: int, num_channels: int, eps: float = 1e-5):
        super().__init__()
        self.num_groups, self.eps = num_groups, eps
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x: SparseTensor) -> SparseTensor:
        f = x.feats.float()
        n, c = f.shape
        g = f.view(n, self.num_groups, c // self.num_groups)
        out = torch.empty_like(g)
        # One sample at a time with plain reductions: index_add_ of millions of rows onto a few loses most of the
        # sum on Apple GPUs (PyTorch 2.13), which turned the statistics of large inputs into NaN.
        batch = x.coords[:, 0]
        for b in range(x.batch_size):
            rows = slice(None) if x.batch_size == 1 else (batch == b).nonzero().squeeze(1)
            gb = g[rows]
            if gb.shape[0] == 0:
                continue
            mean = gb.mean(dim=(0, 2), keepdim=True)
            var = ((gb - mean) ** 2).mean(dim=(0, 2), keepdim=True)
            out[rows] = (gb - mean) / torch.sqrt(var + self.eps)
        return x.replace((out.reshape(n, c) * self.weight + self.bias).to(x.dtype))


class SparseActivation(nn.Module):
    def __init__(self, fn: nn.Module):
        super().__init__()
        self.fn = fn

    def forward(self, x: SparseTensor) -> SparseTensor:
        return x.replace(self.fn(x.feats))


class SparseDownsample(nn.Module):
    def __init__(self, factor: int = 2, reduce: str = "mean"):
        super().__init__()
        self.factor, self.reduce = factor, reduce

    def forward(self, x: SparseTensor) -> SparseTensor:
        return ops.sparse_downsample(x, self.factor, self.reduce)


class SparseSubdivide(nn.Module):
    def __init__(self, factor: int = 2, mode: str = "repeat"):
        super().__init__()
        self.factor, self.mode = factor, mode

    def forward(self, x: SparseTensor, reference: Optional[torch.Tensor] = None) -> SparseTensor:
        return ops.sparse_subdivide(x, self.factor, reference, self.mode)


class SparseSelfAttention(nn.Module):
    """Multi-head self-attention over voxels. ``mode``: full, windowed or serialized."""

    def __init__(self, dim: int, num_heads: int = 8, mode: str = "full", window_size: int = 8,
                 shift: int = 0, patch_size: int = 1024):
        super().__init__()
        self.num_heads, self.mode = num_heads, mode
        self.window_size, self.shift, self.patch_size = window_size, shift, patch_size
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: SparseTensor) -> SparseTensor:
        key = ("attn", self.mode, self.window_size, self.shift, self.patch_size)
        if key not in x._cache:
            x._cache[key] = ops.attention_groups(x, self.mode, self.window_size, self.shift, self.patch_size)
        q, k, v = self.qkv(x.feats).chunk(3, dim=-1)
        return x.replace(self.proj(ops.sparse_attention(q, k, v, x._cache[key], self.num_heads)))


class SparseCrossAttention(nn.Module):
    """Voxels attend to a dense token sequence (B, L, context_dim)."""

    def __init__(self, dim: int, context_dim: int, num_heads: int = 8):
        super().__init__()
        self.num_heads = num_heads
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(context_dim, dim * 2)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: SparseTensor, context: torch.Tensor) -> SparseTensor:
        k, v = self.kv(context).chunk(2, dim=-1)
        out = ops.sparse_cross_attention(self.q(x.feats), x.coords[:, 0].long(), k, v, self.num_heads)
        return x.replace(self.proj(out))


def sinusoidal_embedding(values: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    """(..., ) -> (..., dim) sin/cos embedding."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=values.device, dtype=torch.float32) / half)
    args = values[..., None].float() * freqs
    emb = torch.cat([torch.cos(args), torch.sin(args)], -1)
    return torch.nn.functional.pad(emb, (0, dim - emb.shape[-1]))


def coord_embedding(xyz: torch.Tensor, dim: int) -> torch.Tensor:
    """Absolute position embedding of integer (N, 3) coords: one sinusoid bank per axis."""
    per_axis = dim // 3
    emb = torch.cat([sinusoidal_embedding(xyz[:, a], per_axis) for a in range(3)], -1)
    return torch.nn.functional.pad(emb, (0, dim - emb.shape[-1]))
