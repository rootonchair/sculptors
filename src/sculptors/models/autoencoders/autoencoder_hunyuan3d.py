"""Hunyuan3D shape VAE, decoder side: latent tokens to an occupancy field queried at points.

Port of the decoder of ``ShapeVAE`` from https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1 (``hy3dshape``; the same
architecture as Hunyuan3D 2.0's, whose turbo VAEs for FlashVDM have a narrower point decoder). Parameter names match the original checkpoint. The point encoder, which needs
farthest-point sampling from ``torch_cluster``, is not ported: generation only decodes.
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...configuration_utils import register_to_config
from ..modeling_outputs import DecoderOutput
from ..modeling_utils import ModelMixin


class _FourierEmbedder(nn.Module):
    """``x``, then the sines and the cosines of ``x`` times ``2^0 .. 2^(num_freqs - 1)`` (times pi if asked)."""

    def __init__(self, num_freqs: int = 8, include_pi: bool = False):
        super().__init__()
        freqs = 2.0 ** torch.arange(num_freqs, dtype=torch.float32)
        self.register_buffer("frequencies", freqs * torch.pi if include_pi else freqs, persistent=False)
        self.out_dim = 3 * (num_freqs * 2 + 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embed = (x[..., None].contiguous() * self.frequencies).view(*x.shape[:-1], -1)
        return torch.cat((x, embed.sin(), embed.cos()), dim=-1)


class _MLP(nn.Module):
    def __init__(self, width: int, expand_ratio: int = 4):
        super().__init__()
        self.c_fc, self.c_proj, self.gelu = nn.Linear(width, width * expand_ratio), nn.Linear(width * expand_ratio, width), nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(self.gelu(self.c_fc(x)))


def _qk_norm(width: int, heads: int, enabled: bool) -> nn.Module:
    return nn.LayerNorm(width // heads, eps=1e-6) if enabled else nn.Identity()


class _SelfAttention(nn.Module):
    """``c_qkv`` laid out per head as ``[q | k | v]``, as in the original."""

    def __init__(self, width: int, heads: int, qkv_bias: bool, qk_norm: bool):
        super().__init__()
        self.heads = heads
        self.c_qkv = nn.Linear(width, width * 3, bias=qkv_bias)
        self.c_proj = nn.Linear(width, width)
        self.attention = nn.Module()
        self.attention.q_norm = _qk_norm(width, heads, qk_norm)
        self.attention.k_norm = _qk_norm(width, heads, qk_norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, width = x.shape
        q, k, v = self.c_qkv(x).view(b, n, self.heads, -1).split(width // self.heads, dim=-1)
        q, k = self.attention.q_norm(q), self.attention.k_norm(k)
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return self.c_proj(out.transpose(1, 2).reshape(b, n, -1))


class _CrossAttention(nn.Module):
    """``c_q`` and ``c_kv``, the latter laid out per head as ``[k | v]``."""

    def __init__(self, width: int, heads: int, qkv_bias: bool, qk_norm: bool):
        super().__init__()
        self.heads = heads
        self.c_q = nn.Linear(width, width, bias=qkv_bias)
        self.c_kv = nn.Linear(width, width * 2, bias=qkv_bias)
        self.c_proj = nn.Linear(width, width)
        self.attention = nn.Module()
        self.attention.q_norm = _qk_norm(width, heads, qk_norm)
        self.attention.k_norm = _qk_norm(width, heads, qk_norm)

    def project_kv(self, data: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Keys and values ``(b, heads, n_data, head_dim)`` of the latent tokens: computed once per shape."""
        b, n, width = data.shape
        k, v = self.c_kv(data).view(b, n, self.heads, -1).split(width // self.heads, dim=-1)
        return self.attention.k_norm(k).transpose(1, 2), v.transpose(1, 2)

    def forward(self, x: torch.Tensor, kv: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        b, n, _ = x.shape
        q = self.attention.q_norm(self.c_q(x).view(b, n, self.heads, -1)).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, kv[0], kv[1])
        return self.c_proj(out.transpose(1, 2).reshape(b, n, -1))


class _ResidualAttentionBlock(nn.Module):
    def __init__(self, width: int, heads: int, qkv_bias: bool, qk_norm: bool):
        super().__init__()
        self.attn = _SelfAttention(width, heads, qkv_bias, qk_norm)
        self.ln_1 = nn.LayerNorm(width, eps=1e-6)
        self.mlp = _MLP(width)
        self.ln_2 = nn.LayerNorm(width, eps=1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))


class _GeoDecoder(nn.Module):
    """Points to occupancy logits: Fourier features of each point attend to the decoded latent tokens."""

    def __init__(self, fourier: _FourierEmbedder, width: int, heads: int, mlp_expand_ratio: int, qkv_bias: bool,
                 qk_norm: bool, ln_post: bool, downsample_ratio: int = 1):
        super().__init__()
        self.fourier_embedder = fourier
        # FlashVDM's turbo decoders are narrower: the decoded tokens are projected to width / downsample_ratio
        data_width, width, heads = width, width // downsample_ratio, heads // downsample_ratio
        self.query_proj = nn.Linear(fourier.out_dim, width)
        self.latents_proj = nn.Linear(data_width, width) if downsample_ratio != 1 else None
        self.cross_attn_decoder = nn.Module()
        block = self.cross_attn_decoder
        block.attn = _CrossAttention(width, heads, qkv_bias, qk_norm and ln_post)
        block.ln_1 = nn.LayerNorm(width, eps=1e-6)
        block.ln_2 = nn.LayerNorm(width, eps=1e-6)
        block.ln_3 = nn.LayerNorm(width, eps=1e-6)
        block.mlp = _MLP(width, mlp_expand_ratio)
        self.ln_post = nn.LayerNorm(width) if ln_post else None
        self.output_proj = nn.Linear(width, 1)

    def project_latents(self, latents: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        block = self.cross_attn_decoder
        if self.latents_proj is not None:
            latents = self.latents_proj(latents)
        return block.attn.project_kv(block.ln_2(latents))

    def forward(self, points: torch.Tensor, kv: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        block = self.cross_attn_decoder
        x = self.query_proj(self.fourier_embedder(points).to(kv[0].dtype))
        x = x + block.attn(block.ln_1(x), kv)
        x = x + block.mlp(block.ln_3(x))
        if self.ln_post is not None:
            x = self.ln_post(x)
        return self.output_proj(x)


class Hunyuan3DShapeVAE(ModelMixin):
    """
    The shape VAE of Hunyuan3D 2.0 and 2.1, introduced in [Hunyuan3D 2.0: Scaling Diffusion Models for High
    Resolution Textured 3D Assets Generation](https://huggingface.co/papers/2501.12202). Only its decoder is ported.

    The latent is a set of `num_latents` tokens. [`~Hunyuan3DShapeVAE.decode_latents`] runs them through a
    transformer once per shape; [`~Hunyuan3DShapeVAE.query`] then answers occupancy logits at any points, positive
    inside, by cross-attention from the points' Fourier features to the decoded tokens.

    Parameters:
        num_latents (`int`, defaults to 4096):
            The number of latent tokens.
        embed_dim (`int`, defaults to 64):
            The number of channels of a latent token.
        width (`int`, defaults to 1024):
            The number of channels inside the decoder.
        heads (`int`, defaults to 16):
            The number of attention heads.
        num_decoder_layers (`int`, defaults to 16):
            The number of self-attention blocks of the decoder.
        num_freqs (`int`, defaults to 8):
            The number of Fourier frequencies of the point embedding.
        include_pi (`bool`, defaults to `False`):
            Whether the frequencies are multiplied by pi.
        qkv_bias (`bool`, defaults to `False`):
            Whether the attention projections have biases.
        qk_norm (`bool`, defaults to `True`):
            Whether queries and keys are layer-normalised per head.
        geo_decoder_mlp_expand_ratio (`int`, defaults to 4):
            The width ratio of the point decoder's MLP.
        geo_decoder_downsample_ratio (`int`, defaults to 1):
            The point decoder works at `width / geo_decoder_downsample_ratio` channels with as many fewer heads, the
            decoded tokens projected down to it (2 in the turbo VAEs of FlashVDM).
        geo_decoder_ln_post (`bool`, defaults to `True`):
            Whether the point decoder normalises before its output layer (it then also normalises queries and keys).
        scale_factor (`float`, defaults to 1.0039506158752403):
            The flow model's latents are the VAE's times this factor.
        torso_dtype (`str`, *optional*):
            The precision the authors run the model in, `"float16"`; [`~ModelMixin.cast`] casts the whole model.
    """

    @register_to_config
    def __init__(self, num_latents: int = 4096, embed_dim: int = 64, width: int = 1024, heads: int = 16,
                 num_decoder_layers: int = 16, num_freqs: int = 8, include_pi: bool = False, qkv_bias: bool = False,
                 qk_norm: bool = True, geo_decoder_mlp_expand_ratio: int = 4, geo_decoder_ln_post: bool = True,
                 geo_decoder_downsample_ratio: int = 1, scale_factor: float = 1.0039506158752403, torso_dtype: Optional[str] = None):
        super().__init__()
        self.latent_shape = (num_latents, embed_dim)
        fourier = _FourierEmbedder(num_freqs, include_pi)
        self.post_kl = nn.Linear(embed_dim, width)
        self.transformer = nn.Module()
        self.transformer.resblocks = nn.ModuleList(_ResidualAttentionBlock(width, heads, qkv_bias, qk_norm)
                                                   for _ in range(num_decoder_layers))
        self.geo_decoder = _GeoDecoder(fourier, width, heads, geo_decoder_mlp_expand_ratio, qkv_bias, qk_norm,
                                       geo_decoder_ln_post, geo_decoder_downsample_ratio)

    def decode_latents(self, latents: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Run the latent tokens through the decoder's transformer, once per shape.

        Args:
            latents (`torch.Tensor` of shape `(batch_size, num_latents, embed_dim)`):
                The latents as the flow model produces them (divided by `scale_factor` here).

        Returns:
            `Tuple[torch.Tensor, torch.Tensor]`: The keys and values the point queries attend to.
        """
        x = self.post_kl(1.0 / self.config.scale_factor * latents)  # as the original writes it
        for block in self.transformer.resblocks:
            x = block(x)
        return self.geo_decoder.project_latents(x)

    def query(self, tokens: Tuple[torch.Tensor, torch.Tensor], points: torch.Tensor, chunk_size: int = 8000) -> torch.Tensor:
        """
        Occupancy logits at points, positive inside.

        Args:
            tokens (`Tuple[torch.Tensor, torch.Tensor]`):
                What [`~Hunyuan3DShapeVAE.decode_latents`] returned.
            points (`torch.Tensor` of shape `(batch_size, num_points, 3)`):
                The points, in the model's frame (shapes lie in `[-1, 1]^3`).
            chunk_size (`int`, *optional*, defaults to 8000):
                The number of points per call, the original's default.

        Returns:
            `torch.Tensor` of shape `(batch_size, num_points)`: The logits, in float32.
        """
        # The original casts the query points to the model's dtype before embedding them (float16 by default).
        points = points.to(tokens[0].device, tokens[0].dtype)
        out = [self.geo_decoder(points[:, s:s + chunk_size], tokens) for s in range(0, points.shape[1], chunk_size)]
        return torch.cat(out, dim=1)[..., 0].float()

    def forward(self, latents: torch.Tensor, points: torch.Tensor, return_dict: bool = True
                ) -> Union[DecoderOutput, Tuple[torch.Tensor]]:
        """Decode `latents` and query them at `points`; see [`~Hunyuan3DShapeVAE.query`]."""
        logits = self.query(self.decode_latents(latents), points)
        return DecoderOutput(logits) if return_dict else (logits,)
