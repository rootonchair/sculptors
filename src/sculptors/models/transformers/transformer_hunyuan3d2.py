"""Hunyuan3D 2.0 flow transformer: a Flux-style DiT over the latent tokens of a shape, with double-stream blocks
(latent and image tokens with their own weights, joint attention) followed by single-stream blocks.

Port of ``Hunyuan3DDiT`` from https://github.com/Tencent-Hunyuan/Hunyuan3D-2 (``hy3dgen.shapegen``), used by
Hunyuan3D 2.0, 2mini and 2mv and their fast and turbo variants. Parameter names match the original checkpoints.
The original passes no positional encoding (its ``pe`` is always ``None``): the tokens are a set.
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


def _timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 10000, time_factor: float = 1000.0) -> torch.Tensor:
    """The original's ``timestep_embedding``: `time_factor * t` in `t`'s dtype, cosines then sines of `dim / 2`
    frequencies computed in float32, cast back to `t`'s dtype."""
    t = time_factor * t
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half).to(t.device)
    args = t[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    return embedding.to(t) if torch.is_floating_point(t) else embedding


class _MLPEmbedder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int):
        super().__init__()
        self.in_layer = nn.Linear(in_dim, hidden_dim)
        self.silu = nn.SiLU()
        self.out_layer = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_layer(self.silu(self.in_layer(x)))


class _RMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        return (x * torch.rsqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + 1e-6)).to(dtype=dtype) * self.scale


class _QKNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.query_norm = _RMSNorm(dim)
        self.key_norm = _RMSNorm(dim)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.query_norm(q).to(v), self.key_norm(k).to(v)


def _split_qkv(qkv: torch.Tensor, heads: int):
    """``B L (K H D) -> K B H L D`` with `K = 3`."""
    b, n, c = qkv.shape
    return qkv.view(b, n, 3, heads, c // (3 * heads)).permute(2, 0, 3, 1, 4)


def _attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    x = F.scaled_dot_product_attention(q, k, v)
    b, h, n, d = x.shape
    return x.transpose(1, 2).reshape(b, n, h * d)


class _SelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, qkv_bias: bool):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.norm = _QKNorm(dim // num_heads)
        self.proj = nn.Linear(dim, dim)


class _Modulation(nn.Module):
    def __init__(self, dim: int, double: bool):
        super().__init__()
        self.multiplier = 6 if double else 3
        self.lin = nn.Linear(dim, self.multiplier * dim)

    def forward(self, vec: torch.Tensor):
        return self.lin(F.silu(vec))[:, None, :].chunk(self.multiplier, dim=-1)  # (shift, scale, gate) once or twice


def _mlp(hidden: int, ratio: float) -> nn.Sequential:
    inner = int(hidden * ratio)
    return nn.Sequential(nn.Linear(hidden, inner), nn.GELU(approximate="tanh"), nn.Linear(inner, hidden))


class _DoubleStreamBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: float, qkv_bias: bool):
        super().__init__()
        self.num_heads = num_heads
        for side in ("img", "txt"):
            setattr(self, f"{side}_mod", _Modulation(hidden_size, double=True))
            setattr(self, f"{side}_norm1", nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6))
            setattr(self, f"{side}_attn", _SelfAttention(hidden_size, num_heads, qkv_bias))
            setattr(self, f"{side}_norm2", nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6))
            setattr(self, f"{side}_mlp", _mlp(hidden_size, mlp_ratio))

    def _qkv(self, side: str, x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor):
        attn = getattr(self, f"{side}_attn")
        q, k, v = _split_qkv(attn.qkv((1 + scale) * getattr(self, f"{side}_norm1")(x) + shift), self.num_heads)
        q, k = attn.norm(q, k, v)
        return q, k, v

    def forward(self, img: torch.Tensor, txt: torch.Tensor, vec: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        i_shift1, i_scale1, i_gate1, i_shift2, i_scale2, i_gate2 = self.img_mod(vec)
        t_shift1, t_scale1, t_gate1, t_shift2, t_scale2, t_gate2 = self.txt_mod(vec)
        img_q, img_k, img_v = self._qkv("img", img, i_shift1, i_scale1)
        txt_q, txt_k, txt_v = self._qkv("txt", txt, t_shift1, t_scale1)
        attn = _attention(torch.cat((txt_q, img_q), dim=2), torch.cat((txt_k, img_k), dim=2), torch.cat((txt_v, img_v), dim=2))
        txt_attn, img_attn = attn[:, :txt.shape[1]], attn[:, txt.shape[1]:]
        img = img + i_gate1 * self.img_attn.proj(img_attn)
        img = img + i_gate2 * self.img_mlp((1 + i_scale2) * self.img_norm2(img) + i_shift2)
        txt = txt + t_gate1 * self.txt_attn.proj(txt_attn)
        txt = txt + t_gate2 * self.txt_mlp((1 + t_scale2) * self.txt_norm2(txt) + t_shift2)
        return img, txt


class _SingleStreamBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: float):
        super().__init__()
        self.hidden_size, self.num_heads = hidden_size, num_heads
        self.mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.linear1 = nn.Linear(hidden_size, hidden_size * 3 + self.mlp_hidden_dim)
        self.linear2 = nn.Linear(hidden_size + self.mlp_hidden_dim, hidden_size)
        self.norm = _QKNorm(hidden_size // num_heads)
        self.pre_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.mlp_act = nn.GELU(approximate="tanh")
        self.modulation = _Modulation(hidden_size, double=False)

    def forward(self, x: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.modulation(vec)
        qkv, mlp = torch.split(self.linear1((1 + scale) * self.pre_norm(x) + shift), [3 * self.hidden_size, self.mlp_hidden_dim], dim=-1)
        q, k, v = _split_qkv(qkv, self.num_heads)
        q, k = self.norm(q, k, v)
        return x + gate * self.linear2(torch.cat((_attention(q, k, v), self.mlp_act(mlp)), 2))


class _LastLayer(nn.Module):
    def __init__(self, hidden_size: int, out_channels: int):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, out_channels)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size))

    def forward(self, x: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(vec).chunk(2, dim=1)
        return self.linear((1 + scale[:, None, :]) * self.norm_final(x) + shift[:, None, :])


class Hunyuan3D2Transformer(ModelMixin):
    """
    The flow transformer of Hunyuan3D 2.0, introduced in [Hunyuan3D 2.0: Scaling Diffusion Models for High
    Resolution Textured 3D Assets Generation](https://huggingface.co/papers/2501.12202).

    The latent tokens and the image tokens pass through `depth` double-stream blocks, which attend jointly but keep
    separate weights, then through `depth_single_blocks` blocks over the joined sequence. The timestep (and, in the
    guidance-distilled fast and turbo models, the guidance scale) modulates every block.

    Parameters:
        in_channels (`int`, defaults to 64):
            The channels of a latent token.
        context_in_dim (`int`, defaults to 1536):
            The channels of an image token (DINOv2-giant).
        hidden_size (`int`, defaults to 1024):
            The width of the transformer.
        mlp_ratio (`float`, defaults to 4.0):
            The hidden width of the MLPs over `hidden_size`.
        num_heads (`int`, defaults to 16):
            The attention heads.
        depth (`int`, defaults to 16):
            The double-stream blocks.
        depth_single_blocks (`int`, defaults to 32):
            The single-stream blocks.
        qkv_bias (`bool`, defaults to `True`):
            Whether the attention projections of the double-stream blocks have biases.
        time_factor (`float`, defaults to 1000.0):
            The period of the sinusoidal embedding of the timestep and the guidance scale (the original passes it in
            the place of the period; both are multiplied by 1000 first).
        guidance_embed (`bool`, defaults to `False`):
            Whether the model takes the guidance scale as an input (the fast and turbo models) instead of being
            guided by two passes.
        torso_dtype (`str`, *optional*):
            The precision the authors run the model in, `"float16"`; [`~ModelMixin.cast`] casts the whole model.
    """

    @register_to_config
    def __init__(self, in_channels: int = 64, context_in_dim: int = 1536, hidden_size: int = 1024, mlp_ratio: float = 4.0,
                 num_heads: int = 16, depth: int = 16, depth_single_blocks: int = 32, qkv_bias: bool = True,
                 time_factor: float = 1000.0, guidance_embed: bool = False, torso_dtype: Optional[str] = None):
        super().__init__()
        self.latent_in = nn.Linear(in_channels, hidden_size)
        self.time_in = _MLPEmbedder(256, hidden_size)
        self.cond_in = nn.Linear(context_in_dim, hidden_size)
        self.guidance_in = _MLPEmbedder(256, hidden_size) if guidance_embed else nn.Identity()
        self.double_blocks = nn.ModuleList(_DoubleStreamBlock(hidden_size, num_heads, mlp_ratio, qkv_bias) for _ in range(depth))
        self.single_blocks = nn.ModuleList(_SingleStreamBlock(hidden_size, num_heads, mlp_ratio) for _ in range(depth_single_blocks))
        self.final_layer = _LastLayer(hidden_size, in_channels)

    def forward(self, hidden_states: torch.Tensor, timestep: torch.Tensor, encoder_hidden_states: torch.Tensor,
                guidance: Optional[torch.Tensor] = None, return_dict: bool = True) -> Union[TransformerOutput, Tuple[torch.Tensor]]:
        """
        Predict the velocity of the latent tokens.

        Args:
            hidden_states (`torch.Tensor` of shape `(batch_size, num_latents, in_channels)`):
                The noisy latent tokens.
            timestep (`torch.Tensor` of shape `(batch_size,)`):
                The noise level in `[0, 1]`, in the model's dtype as the original passes it (0 is noise, 1 data).
            encoder_hidden_states (`torch.Tensor` of shape `(batch_size, num_image_tokens, context_in_dim)`):
                The image tokens.
            guidance (`torch.Tensor` of shape `(batch_size,)`, *optional*):
                The guidance scale; required by guidance-distilled models, ignored otherwise.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return a [`TransformerOutput`] or a tuple.

        Returns:
            [`TransformerOutput`] or `tuple`: The velocity, of the shape of `hidden_states`.
        """
        latent = self.latent_in(hidden_states)
        # The original passes time_factor as the third positional argument, which is max_period: the frequencies
        # span a period of time_factor, and the multiplier stays at its default of 1000. The weights were trained so.
        period = self.config.time_factor
        vec = self.time_in(_timestep_embedding(timestep, 256, max_period=period).to(dtype=latent.dtype))
        if self.config.guidance_embed:
            if guidance is None:
                raise ValueError("this model is guidance-distilled: pass `guidance`")
            vec = vec + self.guidance_in(_timestep_embedding(guidance, 256, max_period=period))
        cond = self.cond_in(encoder_hidden_states)
        for block in self.double_blocks:
            latent, cond = block(latent, cond, vec)
        x = torch.cat((cond, latent), 1)
        for block in self.single_blocks:
            x = block(x, vec)
        out = self.final_layer(x[:, cond.shape[1]:, ...], vec)
        return TransformerOutput(sample=out) if return_dict else (out,)
