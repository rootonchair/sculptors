"""TripoSG VAE: a surface point cloud <-> a set of latent tokens <-> an SDF queried at any point.

Port of ``TripoSGVAEModel`` from https://github.com/VAST-AI-Research/TripoSG (MIT).
Parameter names match the original checkpoint.
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

import torch
import torch.nn as nn

from ...configuration_utils import register_to_config
from ..modeling_outputs import DecoderOutput, EncoderOutput
from ..modeling_utils import ModelMixin
from ..transformers.transformer_triposg import DiTBlock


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
    """
    The shape VAE of TripoSG, introduced in [TripoSG: High-Fidelity 3D Shape Synthesis using Large-Scale Rectified
    Flow Models](https://huggingface.co/papers/2502.06608).

    It works on a set of latent tokens. [`~TripoSGVAE.encode`] turns points sampled on a surface, with their
    normals, into latent tokens. [`~TripoSGVAE.decode`] turns tokens and query points into one signed value per
    point: negative inside, zero on the surface (a truncated, scaled signed distance).

    Parameters:
        in_channels (`int`, defaults to 3):
            The number of coordinates of a point.
        latent_channels (`int`, defaults to 64):
            The number of channels of a latent token.
        num_attention_heads (`int`, defaults to 8):
            The number of attention heads.
        width_encoder (`int`, defaults to 512):
            The number of channels inside the encoder.
        width_decoder (`int`, defaults to 1024):
            The number of channels inside the decoder.
        num_layers_encoder (`int`, defaults to 8):
            The number of encoder blocks.
        num_layers_decoder (`int`, defaults to 16):
            The number of decoder blocks.
        embed_frequency (`int`, defaults to 8):
            The number of frequencies of the positional embedding of a point.
        embed_include_pi (`bool`, defaults to `False`):
            Whether the frequencies of the positional embedding are multiplied by pi.
        torso_dtype (`str`, *optional*):
            The precision the authors run the model in, `"float16"` for the released checkpoint.
            `from_pretrained(dtype="auto")` casts the whole model to it.
    """

    @register_to_config
    def __init__(self, in_channels: int = 3, latent_channels: int = 64, num_attention_heads: int = 8,
                 width_encoder: int = 512, width_decoder: int = 1024, num_layers_encoder: int = 8,
                 num_layers_decoder: int = 16, embed_frequency: int = 8, embed_include_pi: bool = False,
                 torso_dtype: Optional[str] = None):
        super().__init__()
        self.in_channels, self.latent_channels = in_channels, latent_channels
        self.embedder = FrequencyEmbedding(embed_frequency, in_channels, embed_include_pi)
        self.encoder = _Encoder(in_channels + self.embedder.out_dim, width_encoder, num_attention_heads, num_layers_encoder)
        self.decoder = _Decoder(self.embedder.out_dim, width_decoder, num_attention_heads, num_layers_decoder)
        self.quant = nn.Linear(width_encoder, latent_channels * 2)
        self.post_quant = nn.Linear(latent_channels, width_decoder)

    # -- encode ---------------------------------------------------------------
    def encode(self, surface: torch.Tensor, num_tokens: int = 2048, generator: Optional[torch.Generator] = None,
               sample_posterior: bool = True, return_dict: bool = True) -> Union[EncoderOutput, Tuple[torch.Tensor]]:
        """
        Encode points sampled on a surface into latent tokens.

        The token positions are a farthest-point subset of a random subset of the input, as in the original. The
        original takes its farthest-point sampling from `torch_cluster`; the one here picks the same kind of subset
        but not the same points, so encodings match the original's only statistically.

        Args:
            surface (`torch.Tensor` of shape `(batch_size, num_points, 6)`):
                Points on the surface: positions in `[-1, 1]` and unit normals.
            num_tokens (`int`, *optional*, defaults to 2048):
                The number of latent tokens.
            generator (`torch.Generator`, *optional*):
                The source of randomness for the subset and for sampling the posterior.
            sample_posterior (`bool`, *optional*, defaults to `True`):
                Whether to sample from the posterior. `False` returns its mean.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return a [`EncoderOutput`] instead of a plain tuple.

        Returns:
            [`EncoderOutput`] or `tuple`: The latent tokens, of shape `(batch_size, num_tokens, latent_channels)`:
            as `latents`, or as the only element of a tuple.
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
        latents = mean
        if sample_posterior:
            noise = torch.randn(mean.shape, generator=generator, dtype=torch.float32).to(mean)
            latents = mean + torch.exp(0.5 * logvar.clamp(-30.0, 20.0)) * noise
        return EncoderOutput(latents) if return_dict else (latents,)

    # -- decode ---------------------------------------------------------------
    def decode_latents(self, latents: torch.Tensor) -> torch.Tensor:
        """
        Turn latent tokens into the shape tokens the field is queried from. Do this once per shape, then call
        [`~TripoSGVAE.query`] as many times as needed.

        Args:
            latents (`torch.Tensor` of shape `(batch_size, num_tokens, latent_channels)`):
                The latent tokens.

        Returns:
            `torch.Tensor` of shape `(batch_size, num_tokens, width_decoder)`: The shape tokens.
        """
        x = self.post_quant(latents)
        for block in self.decoder.blocks[:-1]:
            x = block(x)
        return x

    def query(self, tokens: torch.Tensor, points: torch.Tensor, chunk_size: int = 16_384) -> torch.Tensor:
        """
        Evaluate the signed field of a shape at points.

        The result is on the device of `points`. Points already on the model's device stay there and nothing waits
        on the accelerator between chunks, which is several times faster on CUDA. Points on the CPU give a CPU
        result chunk by chunk, so queued chunks cannot pile up in accelerator memory. Memory grows with
        `chunk_size * num_tokens * num_attention_heads`: 16,384 points against 2048 tokens take about 1 GB in
        float32.

        Args:
            tokens (`torch.Tensor` of shape `(batch_size, num_tokens, width_decoder)`):
                The shape tokens from [`~TripoSGVAE.decode_latents`].
            points (`torch.Tensor` of shape `(batch_size, num_queries, 3)`):
                The query points, in `[-1, 1]`.
            chunk_size (`int`, *optional*, defaults to 16384):
                The number of points evaluated at once.

        Returns:
            `torch.Tensor` of shape `(batch_size, num_queries)`: The field values in float32, negative inside.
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

    def decode(self, latents: torch.Tensor, points: torch.Tensor, chunk_size: int = 16_384, return_dict: bool = True
               ) -> Union[DecoderOutput, Tuple[torch.Tensor]]:
        """
        Evaluate the signed field of latent tokens at points: [`~TripoSGVAE.decode_latents`] followed by
        [`~TripoSGVAE.query`].

        Args:
            latents (`torch.Tensor` of shape `(batch_size, num_tokens, latent_channels)`):
                The latent tokens.
            points (`torch.Tensor` of shape `(batch_size, num_queries, 3)`):
                The query points, in `[-1, 1]`.
            chunk_size (`int`, *optional*, defaults to 16384):
                The number of points evaluated at once.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return a [`DecoderOutput`] instead of a plain tuple.

        Returns:
            [`DecoderOutput`] or `tuple`: The field values, negative inside, of shape `(batch_size, num_queries)`:
            as `sample`, or as the only element of a tuple.
        """
        sample = self.query(self.decode_latents(latents), points, chunk_size)
        return DecoderOutput(sample) if return_dict else (sample,)
