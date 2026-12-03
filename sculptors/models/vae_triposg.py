"""TripoSG VAE: a surface point cloud <-> a set of latent tokens <-> an SDF queried at any point.

Port of ``TripoSGVAEModel`` from https://github.com/VAST-AI-Research/TripoSG (MIT).
Parameter names match the original checkpoint.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .modeling_utils import ModelMixin
from .transformer_triposg import DiTBlock


class FrequencyEmbedding(nn.Module):
    """``[x, sin(2^i x), cos(2^i x)]`` for i < num_freqs, per coordinate."""

    def __init__(self, num_freqs: int = 8, input_dim: int = 3, include_pi: bool = False):
        super().__init__()
        freqs = 2.0 ** torch.arange(num_freqs, dtype=torch.float32)
        self.register_buffer("frequencies", freqs * torch.pi if include_pi else freqs, persistent=False)
        self.out_dim = input_dim * (2 * num_freqs + 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embed = (x[..., None] * self.frequencies).reshape(*x.shape[:-1], -1)
        return torch.cat((x, embed.sin(), embed.cos()), -1)


class _Encoder(nn.Module):
    def __init__(self, in_channels: int, dim: int, heads: int, num_layers: int):
        super().__init__()
        self.proj_in = nn.Linear(in_channels, dim)
        self.blocks = nn.ModuleList(
            [DiTBlock(dim, heads, self_attention=False, cross_dim=dim, norm_cross=True, qk_norm=False)]
            + [DiTBlock(dim, heads, qk_norm=False) for _ in range(num_layers)])
        self.norm_out = nn.LayerNorm(dim)

    def forward(self, queries: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        x = self.blocks[0](self.proj_in(queries), self.proj_in(points))
        for block in self.blocks[1:]:
            x = block(x)
        return self.norm_out(x)


class _Decoder(nn.Module):
    def __init__(self, in_channels: int, dim: int, heads: int, num_layers: int):
        super().__init__()
        self.blocks = nn.ModuleList(
            [DiTBlock(dim, heads, qk_norm=False) for _ in range(num_layers)]
            + [DiTBlock(dim, heads, self_attention=False, cross_dim=dim, norm_cross=True, qk_norm=False)])
        self.proj_query = nn.Linear(in_channels, dim)
        self.norm_out = nn.LayerNorm(dim)
        self.proj_out = nn.Linear(dim, 1)


def farthest_point_sample(points: torch.Tensor, num_samples: int) -> torch.Tensor:
    """Indices (num_samples,) of a farthest-point subset of ``points`` (N, 3), starting from point 0."""
    n = points.shape[0]
    chosen = torch.zeros(num_samples, dtype=torch.long, device=points.device)
    dist = torch.full((n,), float("inf"), device=points.device)
    for i in range(1, num_samples):
        dist = torch.minimum(dist, (points - points[chosen[i - 1]]).float().pow(2).sum(-1))
        chosen[i] = dist.argmax()
    return chosen


class TripoSGVAE(ModelMixin):
    """Shape VAE over a latent set.

    ``encode`` turns surface samples (positions and normals) into ``num_tokens``
    latent tokens. ``decode`` turns tokens and query points into a signed value
    per point: negative inside, zero on the surface (a truncated, scaled SDF).
    """

    def __init__(self, in_channels: int = 3, latent_channels: int = 64, num_attention_heads: int = 8,
                 width_encoder: int = 512, width_decoder: int = 1024, num_layers_encoder: int = 8,
                 num_layers_decoder: int = 16, embed_frequency: int = 8, embed_include_pi: bool = False):
        super().__init__()
        self.in_channels, self.latent_channels = in_channels, latent_channels
        self.embedder = FrequencyEmbedding(embed_frequency, in_channels, embed_include_pi)
        self.encoder = _Encoder(in_channels + self.embedder.out_dim, width_encoder, num_attention_heads, num_layers_encoder)
        self.decoder = _Decoder(self.embedder.out_dim, width_decoder, num_attention_heads, num_layers_decoder)
        self.quant = nn.Linear(width_encoder, latent_channels * 2)
        self.post_quant = nn.Linear(latent_channels, width_decoder)

    # -- encode ---------------------------------------------------------------
    def encode(self, surface: torch.Tensor, num_tokens: int = 2048, generator: Optional[torch.Generator] = None,
               sample_posterior: bool = True) -> torch.Tensor:
        """Surface samples (B, N, 6) = positions in [-1, 1] and unit normals -> latents (B, num_tokens, C).

        The token positions are a farthest-point subset of a random ``4 * num_tokens``
        subset of the input, as in the original. The original takes its farthest-point
        sampling from ``torch_cluster``; this one is written here and picks the same kind
        of subset but not the same points, so encodings match the original only statistically.
        """
        b, n, _ = surface.shape
        c = self.in_channels
        pick = torch.randperm(n, generator=generator)[: num_tokens * 4] if n > num_tokens * 4 else torch.arange(n)
        subset = surface[:, pick.to(surface.device)]
        idx = torch.stack([farthest_point_sample(subset[i, :, :c], num_tokens) for i in range(b)])
        queries = torch.gather(subset, 1, idx[..., None].expand(-1, -1, surface.shape[-1]))

        def embed(x: torch.Tensor) -> torch.Tensor:
            return torch.cat([self.embedder(x[..., :c]), x[..., c:]], -1)

        mean, logvar = self.quant(self.encoder(embed(queries), embed(surface))).chunk(2, -1)
        if not sample_posterior:
            return mean
        noise = torch.randn(mean.shape, generator=generator, dtype=torch.float32).to(mean)
        return mean + torch.exp(0.5 * logvar.clamp(-30.0, 20.0)) * noise

    # -- decode ---------------------------------------------------------------
    def decode_latents(self, latents: torch.Tensor) -> torch.Tensor:
        """Latents (B, T, C) -> shape tokens (B, T, width_decoder). Do this once, then ``query`` many times."""
        x = self.post_quant(latents)
        for block in self.decoder.blocks[:-1]:
            x = block(x)
        return x

    def query(self, tokens: torch.Tensor, points: torch.Tensor, chunk_size: int = 16_384) -> torch.Tensor:
        """Signed field values (B, Q), float32, at ``points`` (B, Q, 3) for shape tokens from ``decode_latents``.

        The result is on the device of ``points``. Points already on the model's device stay there and
        nothing waits on the accelerator between chunks, which is several times faster on CUDA. Points on
        the CPU give a CPU result, chunk by chunk, so queued chunks cannot pile up in accelerator memory.
        Memory grows with ``chunk_size * tokens * heads``: 16k points against 2048 tokens is about 1 GB in float32.
        """
        dec = self.decoder
        block = dec.blocks[-1]
        key_value = block.attn2.key_value(tokens)
        out = []
        for start in range(0, points.shape[1], chunk_size):
            q = points[:, start:start + chunk_size].to(tokens.device, tokens.dtype)
            x = block(dec.proj_query(self.embedder(q)), key_value=key_value)
            out.append(-dec.proj_out(dec.norm_out(x))[..., 0].float().to(points.device))
        return torch.cat(out, 1)

    def decode(self, latents: torch.Tensor, points: torch.Tensor, chunk_size: int = 16_384) -> torch.Tensor:
        """Signed field values (B, Q) at ``points`` (B, Q, 3) for latents (B, T, C): ``decode_latents`` then ``query``."""
        return self.query(self.decode_latents(latents), points, chunk_size)
