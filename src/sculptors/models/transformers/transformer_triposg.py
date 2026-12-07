"""TripoSG flow transformer: a DiT over a set of latent tokens with U-ViT style long skips.

Port of ``TripoSGDiTModel`` from https://github.com/VAST-AI-Research/TripoSG (MIT).
Parameter names match the original checkpoint, so its weights load unchanged.
The blocks in this file are also the building blocks of the TripoSG VAE.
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


class FP32LayerNorm(nn.LayerNorm):
    """LayerNorm computed in float32 whatever the input dtype."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = None if self.weight is None else self.weight.float()
        bias = None if self.bias is None else self.bias.float()
        return F.layer_norm(x.float(), self.normalized_shape, weight, bias, self.eps).to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.float().pow(2).mean(-1, keepdim=True)
        return (x * torch.rsqrt(variance + self.eps)).to(x.dtype) * self.weight


class Attention(nn.Module):
    """Multi-head attention with the head layout the released weights were trained with.

    The original model cuts the concatenated ``[q, k, v]`` projection into heads
    first and into q / k / v second (``view(heads, 3 * head_dim)``), not the
    usual other way round. Cross-attention does the same with ``[k, v]``.
    """

    def __init__(self, dim: int, heads: int, cross_dim: Optional[int] = None, qk_norm: bool = False,
                 norm_cross: bool = False, bias: bool = False):
        super().__init__()
        self.heads, self.head_dim, self.is_cross = heads, dim // heads, cross_dim is not None
        self.norm_q = RMSNorm(self.head_dim) if qk_norm else None
        self.norm_k = RMSNorm(self.head_dim) if qk_norm else None
        self.norm_cross = nn.LayerNorm(cross_dim) if norm_cross else None
        self.to_q = nn.Linear(dim, dim, bias=bias)
        self.to_k = nn.Linear(cross_dim or dim, dim, bias=bias)
        self.to_v = nn.Linear(cross_dim or dim, dim, bias=bias)
        self.to_out = nn.ModuleList([nn.Linear(dim, dim)])

    def key_value(self, context: torch.Tensor):
        """Keys and values (B, heads, L, head_dim) of a cross-attention context; reusable across queries."""
        if self.norm_cross is not None:
            context = self.norm_cross(context)
        kv = torch.cat((self.to_k(context), self.to_v(context)), -1)
        k, v = kv.view(kv.shape[0], -1, self.heads, 2 * self.head_dim).split(self.head_dim, -1)
        k = k.transpose(1, 2)
        return (k if self.norm_k is None else self.norm_k(k)), v.transpose(1, 2)

    def forward(self, x: torch.Tensor, context: Optional[torch.Tensor] = None, key_value=None) -> torch.Tensor:
        b, h, d = x.shape[0], self.heads, self.head_dim
        q = self.to_q(x)
        if self.is_cross:
            k, v = key_value if key_value is not None else self.key_value(context)
            q = q.view(b, -1, h, d).transpose(1, 2)
        else:
            qkv = torch.cat((q, self.to_k(x), self.to_v(x)), -1).view(b, -1, h, 3 * d)
            q, k, v = (t.transpose(1, 2) for t in qkv.split(d, -1))
            if self.norm_k is not None:
                k = self.norm_k(k)
        if self.norm_q is not None:
            q = self.norm_q(q)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.to_out[0](out.transpose(1, 2).reshape(b, -1, h * d))


class _GELUProj(nn.Module):
    def __init__(self, dim: int, inner: int):
        super().__init__()
        self.proj = nn.Linear(dim, inner)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.proj(x))


class FeedForward(nn.Module):
    def __init__(self, dim: int, mult: int = 4):
        super().__init__()
        # Index 1 was a dropout in the original; kept as a slot so the weight names line up.
        self.net = nn.ModuleList([_GELUProj(dim, dim * mult), nn.Identity(), nn.Linear(dim * mult, dim)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.net:
            x = layer(x)
        return x


class DiTBlock(nn.Module):
    """Pre-norm block: optional self-attention, optional cross-attention, feed-forward, optional long skip."""

    def __init__(self, dim: int, heads: int, self_attention: bool = True, cross_dim: Optional[int] = None,
                 norm_cross: bool = False, qk_norm: bool = True, skip: bool = False, eps: float = 1e-5):
        super().__init__()
        if self_attention:
            self.norm1 = FP32LayerNorm(dim, eps)
            self.attn1 = Attention(dim, heads, qk_norm=qk_norm)
        if cross_dim is not None:
            self.norm2 = FP32LayerNorm(dim, eps)
            self.attn2 = Attention(dim, heads, cross_dim=cross_dim, qk_norm=qk_norm, norm_cross=norm_cross)
        self.norm3 = FP32LayerNorm(dim, eps)
        self.ff = FeedForward(dim)
        if skip:
            self.skip_norm = FP32LayerNorm(dim, eps)
            self.skip_linear = nn.Linear(2 * dim, dim)
        self.has_self, self.has_cross, self.has_skip = self_attention, cross_dim is not None, skip

    def forward(self, x: torch.Tensor, context: Optional[torch.Tensor] = None, skip: Optional[torch.Tensor] = None,
                key_value=None) -> torch.Tensor:
        if self.has_skip:  # linear then norm, as trained (the original flags this order as a mistake it keeps)
            x = self.skip_norm(self.skip_linear(torch.cat([skip, x], -1)))
        if self.has_self:
            x = x + self.attn1(self.norm1(x))
        if self.has_cross:
            x = x + self.attn2(self.norm2(x), context, key_value)
        return x + self.ff(self.norm3(x))


def timestep_embedding(timesteps: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    """Sinusoidal embedding, sine half first."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32, device=timesteps.device) / half)
    args = timesteps.float()[:, None] * freqs[None]
    return torch.cat([args.sin(), args.cos()], -1)


class _TimestepMLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(dim, dim * 4)
        self.linear_2 = nn.Linear(dim * 4, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_2(F.gelu(self.linear_1(x)))


class TripoSGTransformer(ModelMixin):
    """
    The flow transformer of TripoSG, introduced in [TripoSG: High-Fidelity 3D Shape Synthesis using Large-Scale
    Rectified Flow Models](https://huggingface.co/papers/2502.06608).

    A DiT over a set of latent tokens, conditioned on image tokens through cross-attention. The timestep enters
    as one extra token in front of the latents, and the first half of the blocks feed the second half through
    long skip connections.

    Parameters:
        num_attention_heads (`int`, defaults to 16):
            The number of attention heads.
        width (`int`, defaults to 2048):
            The number of channels of the tokens inside the transformer.
        in_channels (`int`, defaults to 64):
            The number of channels of the latent tokens, in and out.
        num_layers (`int`, defaults to 21):
            The number of transformer blocks.
        cross_attention_dim (`int`, defaults to 1024):
            The number of channels of the image tokens.
        torso_dtype (`str`, *optional*):
            The precision the authors run the model in, `"float16"` for the released checkpoint.
            `from_pretrained(dtype="auto")` casts the whole model to it.
    """

    @register_to_config
    def __init__(self, num_attention_heads: int = 16, width: int = 2048, in_channels: int = 64, num_layers: int = 21,
                 cross_attention_dim: int = 1024, torso_dtype: Optional[str] = None):
        super().__init__()
        self.in_channels, self.width, self.num_layers = in_channels, width, num_layers
        self.time_proj = _TimestepMLP(width)
        self.proj_in = nn.Linear(in_channels, width)
        self.blocks = nn.ModuleList([
            DiTBlock(width, num_attention_heads, cross_dim=cross_attention_dim, skip=layer > num_layers // 2)
            for layer in range(num_layers)
        ])
        self.norm_out = nn.LayerNorm(width)
        self.proj_out = nn.Linear(width, in_channels)

    def forward(self, hidden_states: torch.Tensor, timestep: torch.Tensor, encoder_hidden_states: torch.Tensor,
                return_dict: bool = True) -> Union[TransformerOutput, Tuple[torch.Tensor]]:
        """
        Args:
            hidden_states (`torch.Tensor` of shape `(batch_size, num_tokens, in_channels)`):
                The noisy latent tokens.
            timestep (`torch.Tensor`):
                The timestep on the scheduler's 0 to 1000 scale: a scalar, or one value per sample.
            encoder_hidden_states (`torch.Tensor` of shape `(batch_size, sequence_length, cross_attention_dim)`):
                The image tokens.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return a [`TransformerOutput`] instead of a plain tuple.

        Returns:
            [`TransformerOutput`] or `tuple`: The predicted flow direction, which for this model is data minus
            noise, of shape `(batch_size, num_tokens, in_channels)`: as `sample`, or as the only element of a tuple.
        """
        n = hidden_states.shape[1]
        timestep = torch.as_tensor(timestep, device=hidden_states.device).reshape(-1).expand(hidden_states.shape[0])
        temb = self.time_proj(timestep_embedding(timestep, self.width).to(hidden_states.dtype))
        x = torch.cat([temb[:, None], self.proj_in(hidden_states)], 1)
        half, skips = self.num_layers // 2, []
        for layer, block in enumerate(self.blocks):
            x = block(x, encoder_hidden_states, skip=skips.pop() if layer > half else None)
            if layer < half:
                skips.append(x)
        sample = self.proj_out(self.norm_out(x)[:, -n:])
        return TransformerOutput(sample) if return_dict else (sample,)
