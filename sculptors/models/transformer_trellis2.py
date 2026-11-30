"""TRELLIS.2 flow transformer: one architecture for the structure, shape-latent and texture-latent stages.

Port of ``SparseStructureFlowModel`` and ``SLatFlowModel`` from
https://github.com/microsoft/TRELLIS.2 (MIT). Both are the same transformer over a
set of voxel tokens with rotary position embeddings from integer voxel coordinates;
the original keeps a dense copy for the 16^3 structure latent and a sparse copy for
the latents on occupied voxels. Here it is one class over ``(tokens, coords)``, and
the parameter names match both original checkpoints.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .modeling_utils import ModelMixin


def _layer_norm32(x: torch.Tensor, norm: Optional[nn.LayerNorm] = None, eps: float = 1e-6) -> torch.Tensor:
    """Layer norm computed in float32 whatever the dtype of ``x``."""
    if norm is None:
        return F.layer_norm(x.float(), x.shape[-1:], eps=eps).to(x.dtype)
    return F.layer_norm(x.float(), x.shape[-1:], norm.weight.float(), norm.bias.float(), norm.eps).to(x.dtype)


def rope_phases(coords: torch.Tensor, head_dim: int, base: float = 10000.0) -> torch.Tensor:
    """Complex rotations (..., head_dim // 2) for integer coordinates (..., 3): one third of the pairs per axis.

    Computed on the device of ``coords`` from frequencies made on the CPU, as the original does: its dense model
    builds the phases on the CPU and its sparse one on the GPU, and the two differ in the last bit."""
    freq_dim = head_dim // 2 // coords.shape[-1]
    freqs = (1.0 / base ** (torch.arange(freq_dim, dtype=torch.float32) / freq_dim)).to(coords.device)
    angles = (coords.float()[..., None] * freqs).flatten(-2)
    angles = F.pad(angles, (0, head_dim // 2 - angles.shape[-1]))  # leftover pairs are not rotated
    return torch.polar(torch.ones_like(angles), angles)


def _rotate(x: torch.Tensor, phases: torch.Tensor) -> torch.Tensor:
    """Apply ``phases`` (L, D/2) to ``x`` (B, L, H, D)."""
    xc = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    return torch.view_as_real(xc * phases[:, None]).flatten(-2).to(x.dtype)


class _RMSNorm(nn.Module):
    """Unit-length queries and keys with a learned scale per head and channel."""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.scale = dim ** 0.5
        self.gamma = nn.Parameter(torch.ones(heads, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (F.normalize(x.float(), dim=-1) * self.gamma * self.scale).to(x.dtype)


class _SelfAttention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.to_qkv = nn.Linear(dim, dim * 3)
        self.q_rms_norm = _RMSNorm(dim // heads, heads)
        self.k_rms_norm = _RMSNorm(dim // heads, heads)
        self.to_out = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, phases: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        q, k, v = self.to_qkv(x).reshape(b, n, 3, self.heads, -1).unbind(2)
        q, k = _rotate(self.q_rms_norm(q), phases), _rotate(self.k_rms_norm(k), phases)
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return self.to_out(out.transpose(1, 2).reshape(b, n, -1))


class _CrossAttention(nn.Module):
    def __init__(self, dim: int, context_dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.to_q = nn.Linear(dim, dim)
        self.to_kv = nn.Linear(context_dim, dim * 2)
        self.q_rms_norm = _RMSNorm(dim // heads, heads)
        self.k_rms_norm = _RMSNorm(dim // heads, heads)
        self.to_out = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        q = self.q_rms_norm(self.to_q(x).reshape(b, n, self.heads, -1))
        k, v = self.to_kv(context).reshape(b, context.shape[1], 2, self.heads, -1).unbind(2)
        out = F.scaled_dot_product_attention(q.transpose(1, 2), self.k_rms_norm(k).transpose(1, 2), v.transpose(1, 2))
        return self.to_out(out.transpose(1, 2).reshape(b, n, -1))


class _FeedForward(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(approximate="tanh"), nn.Linear(hidden, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class _Block(nn.Module):
    """Self-attention, cross-attention to the image tokens, MLP. The timestep sets shift, scale and gate
    of the first and last through one modulation shared by all blocks plus a learned offset per block."""

    def __init__(self, dim: int, context_dim: int, heads: int, mlp_ratio: float):
        super().__init__()
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)  # the other two norms have no parameters
        self.self_attn = _SelfAttention(dim, heads)
        self.cross_attn = _CrossAttention(dim, context_dim, heads)
        self.mlp = _FeedForward(dim, int(dim * mlp_ratio))
        self.modulation = nn.Parameter(torch.randn(6 * dim) / dim ** 0.5)

    def forward(self, x: torch.Tensor, mod: torch.Tensor, context: torch.Tensor, phases: torch.Tensor) -> torch.Tensor:
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = (self.modulation + mod).to(mod.dtype)[:, None].chunk(6, -1)
        x = x + gate_a * self.self_attn(_layer_norm32(x) * (1 + scale_a) + shift_a, phases)
        x = x + self.cross_attn(_layer_norm32(x, self.norm2), context)
        return x + gate_m * self.mlp(_layer_norm32(x) * (1 + scale_m) + shift_m)


class _TimestepEmbedder(nn.Module):
    def __init__(self, dim: int, frequency_dim: int = 256):
        super().__init__()
        self.frequency_dim = frequency_dim
        self.mlp = nn.Sequential(nn.Linear(frequency_dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.frequency_dim // 2
        # computed on the CPU as the original does: a GPU's exp can differ in the last bit, and half-precision
        # blocks turn that bit into a 1% difference of the output
        freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32) / half).to(t.device)
        args = t[:, None].float() * freqs
        return self.mlp(torch.cat([args.cos(), args.sin()], -1).to(self.mlp[0].weight.dtype))


class Trellis2FlowTransformer(ModelMixin):
    """Velocity prediction for a set of voxel tokens.

    ``forward(tokens (B, L, in_channels), timestep, context (B, T, cond_channels), coords (L, 3))
    -> (B, L, out_channels)``. ``coords`` are integer voxel coordinates, the same for every
    sample of the batch (the pipeline runs shapes one at a time). ``timestep`` is in [0, 1000].
    ``resolution`` records the grid the model was trained on; the network does not use it.
    ``torso_dtype`` records the precision the weights were released for (``"bfloat16"``): ``cast`` to it
    puts the blocks' linear layers in that dtype and keeps the input, timestep and output layers in float32.
    """

    _torso = ("blocks",)

    def __init__(self, resolution: int = 16, in_channels: int = 8, out_channels: int = 8, model_channels: int = 1536,
                 cond_channels: int = 1024, num_blocks: int = 30, num_heads: int = 12, mlp_ratio: float = 5.3334,
                 torso_dtype: Optional[str] = None):
        super().__init__()
        self.resolution, self.in_channels, self.out_channels = resolution, in_channels, out_channels
        self.head_dim = model_channels // num_heads
        self.t_embedder = _TimestepEmbedder(model_channels)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(model_channels, 6 * model_channels))
        self.input_layer = nn.Linear(in_channels, model_channels)
        self.blocks = nn.ModuleList(_Block(model_channels, cond_channels, num_heads, mlp_ratio) for _ in range(num_blocks))
        self.out_layer = nn.Linear(model_channels, out_channels)

    def forward(self, hidden_states: torch.Tensor, timestep: torch.Tensor, encoder_hidden_states: torch.Tensor,
                coords: torch.Tensor) -> torch.Tensor:
        dtype, torso = self.input_layer.weight.dtype, self.torso_dtype
        x = self.input_layer(hidden_states.to(dtype)).to(torso)
        timestep = torch.as_tensor(timestep, device=x.device).reshape(-1).expand(x.shape[0])
        mod = self.adaLN_modulation(self.t_embedder(timestep)).to(torso)
        context = encoder_hidden_states.to(torso)
        phases = rope_phases(coords, self.head_dim).to(x.device)
        for block in self.blocks:
            x = block(x, mod, context, phases)
        return self.out_layer(F.layer_norm(x.float(), x.shape[-1:]).to(dtype))
