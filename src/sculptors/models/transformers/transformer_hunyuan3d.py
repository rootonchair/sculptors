"""Hunyuan3D 2.1 flow transformer: a DiT over the latent tokens of a shape, with long skips and mixture-of-experts MLPs.

Port of ``HunYuanDiTPlain`` from https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1 (``hy3dshape``). Parameter names
match the original checkpoint, so its weights load unchanged. The original splits queries, keys and values into
heads after concatenating them, which mixes them across heads (see ``_split_heads``); the weights were trained
that way, so it is kept.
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


def _split_heads(parts, heads: int):
    """The original's head split: ``cat(parts, -1)`` viewed as ``(..., heads, len(parts) * head_dim)`` and cut into
    ``len(parts)`` tensors of ``head_dim``. Head ``h`` of the first output is therefore channels
    ``[h * n * d, h * n * d + d)`` of the concatenation, not channels ``[h * d, (h + 1) * d)`` of the first part."""
    b, s = parts[0].shape[:2]
    n = len(parts)
    x = torch.cat(parts, dim=-1)
    d = x.shape[-1] // heads // n
    x = x.view(b, s, heads, n * d)
    return torch.split(x, d, dim=-1)


class _Timesteps(nn.Module):
    """Sinusoidal embedding with ``num_channels`` frequencies, sines first."""

    def __init__(self, num_channels: int, max_period: int = 10000):
        super().__init__()
        self.num_channels, self.max_period = num_channels, max_period

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.num_channels // 2
        exponent = -math.log(self.max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half
        emb = t[:, None].float() * torch.exp(exponent)[None]
        return torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)


class _TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int, frequency_embedding_size: int, cond_proj_dim: Optional[int] = None):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(hidden_size, frequency_embedding_size), nn.GELU(),
                                 nn.Linear(frequency_embedding_size, hidden_size))
        if cond_proj_dim is not None:
            self.cond_proj = nn.Linear(cond_proj_dim, frequency_embedding_size, bias=False)
        self.time_embed = _Timesteps(hidden_size)

    def forward(self, t: torch.Tensor, condition: Optional[torch.Tensor] = None) -> torch.Tensor:
        t_freq = self.time_embed(t).to(self.mlp[0].weight.dtype)
        if condition is not None:
            t_freq = t_freq + self.cond_proj(condition)
        return self.mlp(t_freq).unsqueeze(1)


class _Attention(nn.Module):
    def __init__(self, dim: int, heads: int, qkv_bias: bool, qk_norm: bool):
        super().__init__()
        self.heads = heads
        self.to_q = nn.Linear(dim, dim, bias=qkv_bias)
        self.to_k = nn.Linear(dim, dim, bias=qkv_bias)
        self.to_v = nn.Linear(dim, dim, bias=qkv_bias)
        head_dim = dim // heads
        self.q_norm = nn.RMSNorm(head_dim, eps=1e-6) if qk_norm else nn.Identity()
        self.k_norm = nn.RMSNorm(head_dim, eps=1e-6) if qk_norm else nn.Identity()
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        q, k, v = (t.transpose(1, 2) for t in _split_heads([self.to_q(x), self.to_k(x), self.to_v(x)], self.heads))
        out = F.scaled_dot_product_attention(self.q_norm(q), self.k_norm(k), v)
        return self.out_proj(out.transpose(1, 2).reshape(b, n, -1))


class _CrossAttention(nn.Module):
    def __init__(self, dim: int, context_dim: int, heads: int, qkv_bias: bool, qk_norm: bool):
        super().__init__()
        self.heads = heads
        self.to_q = nn.Linear(dim, dim, bias=qkv_bias)
        self.to_k = nn.Linear(context_dim, dim, bias=qkv_bias)
        self.to_v = nn.Linear(context_dim, dim, bias=qkv_bias)
        head_dim = dim // heads
        self.q_norm = nn.RMSNorm(head_dim, eps=1e-6) if qk_norm else nn.Identity()
        self.k_norm = nn.RMSNorm(head_dim, eps=1e-6) if qk_norm else nn.Identity()
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        q = self.to_q(x).view(b, n, self.heads, -1)
        k, v = _split_heads([self.to_k(context), self.to_v(context)], self.heads)
        q, k, v = self.q_norm(q).transpose(1, 2), self.k_norm(k).transpose(1, 2), v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.out_proj(out.transpose(1, 2).reshape(b, n, -1))


class _MLP(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.fc1, self.fc2, self.gelu = nn.Linear(width, width * 4), nn.Linear(width * 4, width), nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.gelu(self.fc1(x)))


class _GELUProj(nn.Module):
    """diffusers' ``GELU`` activation module: a projection then GELU, named ``proj``."""

    def __init__(self, dim: int, inner: int):
        super().__init__()
        self.proj = nn.Linear(dim, inner)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.proj(x))


class _FeedForward(nn.Module):
    """diffusers' ``FeedForward(dim, activation_fn="gelu", inner_dim=...)``: ``net.0.proj``, dropout, ``net.2``."""

    def __init__(self, dim: int, inner: int):
        super().__init__()
        self.net = nn.ModuleList([_GELUProj(dim, inner), nn.Dropout(0.0), nn.Linear(inner, dim)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net[2](self.net[0](x))


class _MoEGate(nn.Module):
    def __init__(self, dim: int, num_experts: int, top_k: int):
        super().__init__()
        self.top_k = top_k
        self.weight = nn.Parameter(torch.empty(num_experts, dim))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        scores = F.linear(x, self.weight).softmax(dim=-1)
        weight, index = torch.topk(scores, k=self.top_k, dim=-1, sorted=False)
        return index, weight  # the weights of the chosen experts are not renormalised, as in the original


class _MoEBlock(nn.Module):
    """``top_k`` of ``num_experts`` feed-forward experts per token, weighted by the gate, plus a shared expert."""

    def __init__(self, dim: int, num_experts: int, top_k: int):
        super().__init__()
        self.top_k = top_k
        self.experts = nn.ModuleList(_FeedForward(dim, dim * 4) for _ in range(num_experts))
        self.gate = _MoEGate(dim, num_experts, top_k)
        self.shared_experts = _FeedForward(dim, dim * 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        index, weight = self.gate(flat)
        flat_index, flat_weight = index.reshape(-1), weight.reshape(-1, 1)
        token = torch.arange(flat.shape[0], device=x.device).repeat_interleave(self.top_k)
        out = None
        # experts in order, each adding its weighted output, as the original's moe_infer accumulates them
        for i, expert in enumerate(self.experts):
            sel = (flat_index == i).nonzero().squeeze(1)
            if sel.numel() == 0:
                continue
            y = expert(flat[token[sel]]) * flat_weight[sel]
            out = torch.zeros(flat.shape, dtype=y.dtype, device=x.device) if out is None else out.to(y.dtype)
            out.index_add_(0, token[sel], y)
        out = torch.zeros_like(flat) if out is None else out
        return out.view(shape) + self.shared_experts(x)


class _Block(nn.Module):
    def __init__(self, dim: int, context_dim: int, heads: int, qk_norm: bool, qkv_bias: bool, skip: bool, moe: bool,
                 num_experts: int, top_k: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn1 = _Attention(dim, heads, qkv_bias, qk_norm)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.attn2 = _CrossAttention(dim, context_dim, heads, qkv_bias, qk_norm)
        self.norm3 = nn.LayerNorm(dim, eps=1e-6)
        if skip:
            self.skip_norm = nn.LayerNorm(dim, eps=1e-6)
            self.skip_linear = nn.Linear(2 * dim, dim)
        else:
            self.skip_linear = None
        if moe:
            self.moe = _MoEBlock(dim, num_experts, top_k)
        else:
            self.mlp = _MLP(dim)
        self.use_moe = moe

    def forward(self, x: torch.Tensor, context: torch.Tensor, skip: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.skip_linear is not None:
            x = self.skip_norm(self.skip_linear(torch.cat([skip, x], dim=-1)))
        x = x + self.attn1(self.norm1(x))
        x = x + self.attn2(self.norm2(x), context)
        h = self.norm3(x)
        return x + (self.moe(h) if self.use_moe else self.mlp(h))


class _FinalLayer(nn.Module):
    def __init__(self, dim: int, out_channels: int):
        super().__init__()
        self.norm_final = nn.LayerNorm(dim, eps=1e-6)
        self.linear = nn.Linear(dim, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(self.norm_final(x)[:, 1:])


class Hunyuan3DTransformer(ModelMixin):
    """
    The flow transformer of Hunyuan3D 2.1, introduced in [Hunyuan3D 2.1: From Images to High-Fidelity 3D Assets with
    Production-Ready PBR Material](https://huggingface.co/papers/2506.15442).

    A transformer over the latent tokens of a shape, conditioned on image tokens through cross-attention. The
    timestep is a token prepended to the sequence. The second half of the blocks takes long skips from the first
    half, U-Net style, and the last `num_moe_layers` blocks replace their MLP with a mixture of experts.

    Parameters:
        input_size (`int`, defaults to 4096):
            The number of latent tokens.
        in_channels (`int`, defaults to 64):
            The number of channels of a latent token.
        hidden_size (`int`, defaults to 2048):
            The number of channels inside the transformer.
        context_dim (`int`, defaults to 1024):
            The number of channels of the image tokens.
        depth (`int`, defaults to 21):
            The number of blocks.
        num_heads (`int`, defaults to 16):
            The number of attention heads.
        qk_norm (`bool`, defaults to `True`):
            Whether queries and keys are RMS-normalised per head.
        qkv_bias (`bool`, defaults to `False`):
            Whether the query, key and value projections have biases.
        num_moe_layers (`int`, defaults to 6):
            The number of final blocks whose MLP is a mixture of experts.
        num_experts (`int`, defaults to 8):
            The number of experts of each mixture.
        moe_top_k (`int`, defaults to 2):
            The number of experts each token is sent to.
        guidance_cond_proj_dim (`int`, *optional*):
            The width of a guidance-scale embedding added to the timestep's, for guidance-distilled models.
        torso_dtype (`str`, *optional*):
            The precision the authors run the model in, `"float16"`; [`~ModelMixin.cast`] casts the whole model.
    """

    @register_to_config
    def __init__(self, input_size: int = 4096, in_channels: int = 64, hidden_size: int = 2048, context_dim: int = 1024,
                 depth: int = 21, num_heads: int = 16, qk_norm: bool = True, qkv_bias: bool = False, num_moe_layers: int = 6,
                 num_experts: int = 8, moe_top_k: int = 2, guidance_cond_proj_dim: Optional[int] = None,
                 torso_dtype: Optional[str] = None):
        super().__init__()
        self.in_channels, self.depth = in_channels, depth
        self.x_embedder = nn.Linear(in_channels, hidden_size)
        self.t_embedder = _TimestepEmbedder(hidden_size, hidden_size * 4, guidance_cond_proj_dim)
        self.blocks = nn.ModuleList(
            _Block(hidden_size, context_dim, num_heads, qk_norm, qkv_bias, skip=layer > depth // 2,
                   moe=depth - layer <= num_moe_layers, num_experts=num_experts, top_k=moe_top_k)
            for layer in range(depth))
        self.final_layer = _FinalLayer(hidden_size, in_channels)

    def forward(self, hidden_states: torch.Tensor, timestep: torch.Tensor, encoder_hidden_states: torch.Tensor,
                guidance: Optional[torch.Tensor] = None, return_dict: bool = True) -> Union[TransformerOutput, Tuple[torch.Tensor]]:
        """
        Args:
            hidden_states (`torch.Tensor` of shape `(batch_size, input_size, in_channels)`):
                The noisy latent tokens.
            timestep (`torch.Tensor` of shape `(batch_size,)`):
                The flow time in `[0, 1]`, 0 being noise and 1 data, as the original takes it.
            encoder_hidden_states (`torch.Tensor` of shape `(batch_size, sequence_length, context_dim)`):
                The image tokens.
            guidance (`torch.Tensor`, *optional*):
                The guidance-scale embedding of guidance-distilled models.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return a [`TransformerOutput`] instead of a plain tuple.

        Returns:
            [`TransformerOutput`] or `tuple`: The predicted velocity, of the shape of `hidden_states`.
        """
        t = self.t_embedder(timestep, guidance)
        x = torch.cat([t, self.x_embedder(hidden_states)], dim=1)
        skips = []
        half = self.depth // 2
        for layer, block in enumerate(self.blocks):
            x = block(x, encoder_hidden_states, None if layer <= half else skips.pop())
            if layer < half:
                skips.append(x)
        out = self.final_layer(x)
        return TransformerOutput(out) if return_dict else (out,)
