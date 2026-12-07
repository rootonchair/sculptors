"""SparseFlow transformers: the two velocity predictors of the SparseFlow reference family.

``StructureFlowTransformer`` works on a dense low-resolution occupancy grid and
decides *where* voxels are. ``SparseFlowTransformer`` works on a SparseTensor of
latents at those voxels and decides *what* they hold. Both are conditioned on
image tokens through cross-attention and on the flow time through an additive
embedding. Self-contained: one file for both architectures of the family.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..sparse import SparseCrossAttention, SparseSelfAttention, SparseTensor, coord_embedding, sinusoidal_embedding
from ..configuration_utils import register_to_config
from ..models.modeling_outputs import TransformerOutput
from ..models.modeling_utils import ModelMixin


class TimestepEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        emb = sinusoidal_embedding(t * 1000.0, self.dim)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


class _DenseBlock(nn.Module):
    def __init__(self, dim: int, context_dim: int, num_heads: int):
        super().__init__()
        self.norm1, self.norm2, self.norm3 = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.cross = nn.MultiheadAttention(dim, num_heads, kdim=context_dim, vdim=context_dim, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        x = x + self.cross(self.norm2(x), context, context, need_weights=False)[0]
        return x + self.mlp(self.norm3(x))


class StructureFlowTransformer(ModelMixin):
    """Velocity model over a dense (B, C, R, R, R) grid; R is small (8-16)."""

    @register_to_config
    def __init__(self, resolution: int = 16, in_channels: int = 1, dim: int = 384, context_dim: int = 384,
                 depth: int = 6, num_heads: int = 6):
        super().__init__()
        self.resolution, self.in_channels, self.dim = resolution, in_channels, dim
        self.proj_in = nn.Linear(in_channels, dim)
        self.time_embed = TimestepEmbedding(dim)
        self.blocks = nn.ModuleList(_DenseBlock(dim, context_dim, num_heads) for _ in range(depth))
        self.norm_out = nn.LayerNorm(dim)
        self.proj_out = nn.Linear(dim, in_channels)

    def forward(self, sample: torch.Tensor, timestep: torch.Tensor, encoder_hidden_states: torch.Tensor, return_dict: bool = True):
        b, c, r = sample.shape[0], sample.shape[1], sample.shape[-1]
        grid = torch.stack(torch.meshgrid(*[torch.arange(r, device=sample.device)] * 3, indexing="ij"), -1).reshape(-1, 3)
        x = self.proj_in(sample.flatten(2).transpose(1, 2))
        x = x + coord_embedding(grid, self.dim).to(x.dtype)[None] + self.time_embed(timestep.expand(b))[:, None]
        for block in self.blocks:
            x = block(x, encoder_hidden_states)
        out = self.proj_out(self.norm_out(x)).transpose(1, 2).reshape(b, c, r, r, r)
        return TransformerOutput(out) if return_dict else (out,)


class _SparseBlock(nn.Module):
    def __init__(self, dim: int, context_dim: int, num_heads: int, attn_mode: str, window_size: int, shift: int):
        super().__init__()
        self.norm1, self.norm2, self.norm3 = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = SparseSelfAttention(dim, num_heads, mode=attn_mode, window_size=window_size, shift=shift)
        self.cross = SparseCrossAttention(dim, context_dim, num_heads)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))

    def forward(self, x: SparseTensor, context: torch.Tensor) -> SparseTensor:
        x = x.replace(x.feats + self.attn(x.replace(self.norm1(x.feats))).feats)
        x = x.replace(x.feats + self.cross(x.replace(self.norm2(x.feats)), context).feats)
        return x.replace(x.feats + self.mlp(self.norm3(x.feats)))


class SparseFlowTransformer(ModelMixin):
    """Velocity model over SparseTensor latents.

    ``attn_mode``: ``"full"``, or ``"windowed"`` with windows shifted on every
    other block (Swin style) for larger voxel counts.
    """

    @register_to_config
    def __init__(self, in_channels: int = 8, dim: int = 384, context_dim: int = 384, depth: int = 6,
                 num_heads: int = 6, attn_mode: str = "full", window_size: int = 8):
        super().__init__()
        self.in_channels, self.dim = in_channels, dim
        self.proj_in = nn.Linear(in_channels, dim)
        self.time_embed = TimestepEmbedding(dim)
        self.blocks = nn.ModuleList(
            _SparseBlock(dim, context_dim, num_heads, attn_mode, window_size, shift=(window_size // 2) * (i % 2))
            for i in range(depth)
        )
        self.norm_out = nn.LayerNorm(dim)
        self.proj_out = nn.Linear(dim, in_channels)

    def forward(self, sample: SparseTensor, timestep: torch.Tensor, encoder_hidden_states: torch.Tensor, return_dict: bool = True):
        t = self.time_embed(timestep.expand(sample.batch_size))[sample.coords[:, 0].long()]
        pos = coord_embedding(sample.coords[:, 1:], self.dim).to(sample.dtype)
        x = sample.replace(self.proj_in(sample.feats) + pos + t)
        for block in self.blocks:
            x = block(x, encoder_hidden_states)
        out = x.replace(self.proj_out(self.norm_out(x.feats)))
        return TransformerOutput(out) if return_dict else (out,)
