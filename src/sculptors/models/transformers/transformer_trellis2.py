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
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...configuration_utils import register_to_config
from ..modeling_outputs import TransformerOutput
from ..modeling_utils import ModelMixin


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


class _ProjectedAttention(nn.Module):
    """Pixal3D's image attention: cross-attention to the global tokens plus, for each voxel token, a linear map of
    the image features found where that voxel projects into the image. Named as in the original checkpoints."""

    def __init__(self, dim: int, context_dim: int, heads: int, proj_channels: int):
        super().__init__()
        self.cross_attn_block = _CrossAttention(dim, context_dim, heads)
        self.proj_linear = nn.Linear(proj_channels, dim)

    def forward(self, x: torch.Tensor, context: torch.Tensor, projected: torch.Tensor) -> torch.Tensor:
        return self.proj_linear(projected) + self.cross_attn_block(x, context)


class _FeedForward(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(approximate="tanh"), nn.Linear(hidden, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class _Block(nn.Module):
    """Self-attention, cross-attention to the image tokens, MLP. The timestep sets shift, scale and gate
    of the first and last through one modulation shared by all blocks plus a learned offset per block."""

    def __init__(self, dim: int, context_dim: int, heads: int, mlp_ratio: float, proj_channels: Optional[int] = None):
        super().__init__()
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)  # the other two norms have no parameters
        self.self_attn = _SelfAttention(dim, heads)
        self.cross_attn = (_CrossAttention(dim, context_dim, heads) if proj_channels is None
                           else _ProjectedAttention(dim, context_dim, heads, proj_channels))
        self.mlp = _FeedForward(dim, int(dim * mlp_ratio))
        self.modulation = nn.Parameter(torch.randn(6 * dim) / dim ** 0.5)

    def forward(self, x: torch.Tensor, mod: torch.Tensor, context: torch.Tensor, phases: torch.Tensor,
                projected: Optional[torch.Tensor] = None) -> torch.Tensor:
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = (self.modulation + mod).to(mod.dtype)[:, None].chunk(6, -1)
        x = x + gate_a * self.self_attn(_layer_norm32(x) * (1 + scale_a) + shift_a, phases)
        h = _layer_norm32(x, self.norm2)
        x = x + (self.cross_attn(h, context) if projected is None else self.cross_attn(h, context, projected))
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
    """
    The flow transformer of TRELLIS.2, introduced in [Native and Compact Structured Latents for 3D
    Generation](https://huggingface.co/papers/2512.14692), and of Pixal3D.

    A transformer over a set of voxel tokens, with rotary position embeddings computed from the integer voxel
    coordinates and cross-attention to image tokens. One class serves the structure, shape and texture stages:
    the original keeps a dense copy for the 16^3 structure latent and a sparse copy for the latents on occupied
    voxels, and the parameter names here match both checkpoints.

    Parameters:
        resolution (`int`, defaults to 16):
            The side of the voxel grid the model was trained on. It is recorded for the pipeline; the network
            does not use it.
        in_channels (`int`, defaults to 8):
            The number of channels of the input tokens. For the texture models this includes the shape latent
            appended to the noisy texture latent.
        out_channels (`int`, defaults to 8):
            The number of channels of the output tokens.
        model_channels (`int`, defaults to 1536):
            The number of channels of the tokens inside the transformer.
        cond_channels (`int`, defaults to 1024):
            The number of channels of the image tokens.
        num_blocks (`int`, defaults to 30):
            The number of transformer blocks.
        num_heads (`int`, defaults to 12):
            The number of attention heads.
        mlp_ratio (`float`, defaults to 5.3334):
            The ratio of the width of a block's MLP to `model_channels`.
        torso_dtype (`str`, *optional*):
            The precision the weights were released for, `"bfloat16"` for the released checkpoints. Casting to
            it with [`~ModelMixin.cast`] puts the linear layers of the blocks in that dtype and keeps the input,
            timestep and output layers in float32.
        proj_channels (`int`, *optional*):
            When set, every block also adds image features projected onto its tokens, and `forward` takes them
            as `projected_states` with this many channels. This is Pixal3D's change to the architecture.
        stored_phases (`bool`, defaults to `False`):
            Whether the checkpoint carries the rotary phases of the whole `resolution^3` grid, as Pixal3D's
            structure model does. They are then used for a call on exactly that grid. In the released
            checkpoint they equal the computed ones.
    """

    _torso = ("blocks",)

    @register_to_config
    def __init__(self, resolution: int = 16, in_channels: int = 8, out_channels: int = 8, model_channels: int = 1536,
                 cond_channels: int = 1024, num_blocks: int = 30, num_heads: int = 12, mlp_ratio: float = 5.3334,
                 torso_dtype: Optional[str] = None, proj_channels: Optional[int] = None, stored_phases: bool = False):
        super().__init__()
        self.resolution, self.in_channels, self.out_channels = resolution, in_channels, out_channels
        self.proj_channels = proj_channels
        self.head_dim = model_channels // num_heads
        self.t_embedder = _TimestepEmbedder(model_channels)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(model_channels, 6 * model_channels))
        self.input_layer = nn.Linear(in_channels, model_channels)
        self.blocks = nn.ModuleList(_Block(model_channels, cond_channels, num_heads, mlp_ratio, proj_channels)
                                    for _ in range(num_blocks))
        self.out_layer = nn.Linear(model_channels, out_channels)
        if stored_phases:
            g = torch.arange(resolution)
            grid = torch.stack(torch.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
            self.register_buffer("rope_phases", rope_phases(grid, self.head_dim))

    def _apply(self, fn, recurse=True):
        # ``Module.to(dtype)`` would turn the complex phases into real numbers: move them, never cast them
        phases = self._buffers.pop("rope_phases", None)
        super()._apply(fn, recurse)
        if phases is not None:
            self._buffers["rope_phases"] = phases.to(self.input_layer.weight.device)
        return self

    def forward(self, hidden_states: torch.Tensor, timestep: torch.Tensor, encoder_hidden_states: torch.Tensor,
                coords: torch.Tensor, projected_states: Optional[torch.Tensor] = None, return_dict: bool = True
                ) -> Union[TransformerOutput, Tuple[torch.Tensor]]:
        """
        Args:
            hidden_states (`torch.Tensor` of shape `(batch_size, num_tokens, in_channels)`):
                The noisy voxel tokens.
            timestep (`torch.Tensor`):
                The timestep in `[0, 1000]`: a scalar, or one value per sample.
            encoder_hidden_states (`torch.Tensor` of shape `(batch_size, sequence_length, cond_channels)`):
                The image tokens.
            coords (`torch.Tensor` of shape `(num_tokens, 3)`):
                The integer voxel coordinates of the tokens, shared by every sample of the batch.
            projected_states (`torch.Tensor` of shape `(batch_size, num_tokens, proj_channels)`, *optional*):
                The image features at each token's projection into the image. Required by, and only by, a model
                built with `proj_channels`.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return a [`TransformerOutput`] instead of a plain tuple.

        Returns:
            [`TransformerOutput`] or `tuple`: The predicted velocity, of shape `(batch_size, num_tokens,
            out_channels)`: as `sample`, or as the only element of a tuple.
        """
        if (projected_states is None) != (self.proj_channels is None):
            raise ValueError("projected_states is required by, and only by, a model with proj_channels")
        dtype, torso = self.input_layer.weight.dtype, self.torso_dtype
        x = self.input_layer(hidden_states.to(dtype)).to(torso)
        timestep = torch.as_tensor(timestep, device=x.device).reshape(-1).expand(x.shape[0])
        mod = self.adaLN_modulation(self.t_embedder(timestep)).to(torso)
        context = encoder_hidden_states.to(torso)
        stored = self._buffers.get("rope_phases")
        phases = stored if stored is not None and stored.shape[0] == coords.shape[0] else rope_phases(coords, self.head_dim).to(x.device)
        projected = None if projected_states is None else projected_states.to(torso)
        for block in self.blocks:
            x = block(x, mod, context, phases, projected)
        sample = self.out_layer(F.layer_norm(x.float(), x.shape[-1:]).to(dtype))
        return TransformerOutput(sample) if return_dict else (sample,)
