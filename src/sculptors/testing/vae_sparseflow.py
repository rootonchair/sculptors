"""SparseFlow VAEs: sparse-conv autoencoders between voxel fields and SparseTensor latents.

``SparseSDFVAE`` compresses a sparse SDF band (as produced by ``SDFMeshProcessor.preprocess``)
``2 ** num_levels`` times per axis and decodes latents back to SDF values on a
subdivided grid. ``SparsePBRDecoder`` decodes texture latents to per-voxel
base colour, metallic and roughness. Self-contained: one file for the family.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from ..sparse import SparseConv3d, SparseGroupNorm, SparseSubdivide, SparseTensor
from ..configuration_utils import register_to_config
from ..models.modeling_outputs import DecoderOutput
from ..models.modeling_utils import ModelMixin


class _ResBlock(nn.Module):
    def __init__(self, channels: int, groups: int = 8):
        super().__init__()
        self.norm1, self.norm2 = SparseGroupNorm(groups, channels), SparseGroupNorm(groups, channels)
        self.conv1, self.conv2 = SparseConv3d(channels, channels), SparseConv3d(channels, channels)

    def forward(self, x: SparseTensor) -> SparseTensor:
        h = self.norm1(x)
        h = self.conv1(h.replace(torch.nn.functional.silu(h.feats)))
        h = self.norm2(h)
        h = self.conv2(h.replace(torch.nn.functional.silu(h.feats)))
        return x.replace(x.feats + h.feats)


class SparseSDFVAE(ModelMixin):
    @register_to_config
    def __init__(self, latent_channels: int = 8, channels: int = 64, num_levels: int = 2, sdf_scale: float = 1.0):
        super().__init__()
        self.latent_channels, self.num_levels, self.sdf_scale = latent_channels, num_levels, sdf_scale
        # encoder: SDF band -> latents
        self.enc_in = SparseConv3d(1, channels)
        self.enc_blocks = nn.ModuleList(_ResBlock(channels) for _ in range(num_levels))
        self.enc_down = nn.ModuleList(SparseConv3d(channels, channels, kernel_size=2, stride=2) for _ in range(num_levels))
        self.enc_out = SparseConv3d(channels, latent_channels * 2)
        # decoder: latents -> SDF values
        self.dec_in = SparseConv3d(latent_channels, channels)
        self.dec_blocks = nn.ModuleList(_ResBlock(channels) for _ in range(num_levels + 1))
        self.dec_up = nn.ModuleList(SparseSubdivide(2) for _ in range(num_levels))
        self.dec_up_conv = nn.ModuleList(SparseConv3d(channels, channels) for _ in range(num_levels))
        self.dec_out = SparseConv3d(channels, 1)

    @property
    def downsample_factor(self) -> int:
        return 2**self.num_levels

    def encode(self, sdf: SparseTensor, sample_posterior: bool = False, generator: Optional[torch.Generator] = None
               ) -> Tuple[SparseTensor, SparseTensor]:
        """Sparse SDF band (N, 1) -> (latent, logvar) at ``resolution / downsample_factor``."""
        x = self.enc_in(sdf.replace(sdf.feats / self.sdf_scale))
        for block, down in zip(self.enc_blocks, self.enc_down):
            x = down(block(x))
        mean, logvar = self.enc_out(x).feats.chunk(2, dim=-1)
        if sample_posterior:
            noise = torch.randn(mean.shape, generator=generator, dtype=torch.float32).to(mean)
            mean = mean + torch.exp(0.5 * logvar.clamp(-30, 20)) * noise
        return x.replace(mean), x.replace(logvar)

    def decode(self, latent: SparseTensor, reference: Optional[SparseTensor] = None, return_dict: bool = True):
        """Latents -> (N, 1) SDF values at ``resolution * downsample_factor``.

        Every voxel is split in eight per level. ``reference`` (the fine-level
        coords, e.g. the encoder input during training) prunes children that are
        not in it, so the decoder reproduces a given band instead of a full block.
        """
        x = self.dec_blocks[0](self.dec_in(latent))
        for i, (up, conv) in enumerate(zip(self.dec_up, self.dec_up_conv)):
            ref = None
            if reference is not None:
                factor = 2 ** (self.num_levels - 1 - i)
                ref = reference.coords.clone()
                ref[:, 1:] = torch.div(ref[:, 1:], factor, rounding_mode="floor")
                ref = torch.unique(ref, dim=0)
            x = self.dec_blocks[i + 1](conv(up(x, ref)))
        out = self.dec_out(x)
        out = out.replace(out.feats * self.sdf_scale)
        return DecoderOutput(out) if return_dict else (out,)

    def forward(self, sdf: SparseTensor, return_dict: bool = True):
        return self.decode(self.encode(sdf)[0], reference=sdf, return_dict=return_dict)


class SparsePBRDecoder(ModelMixin):
    """Texture latents -> per-voxel PBR attributes in [0, 1]: RGB, metallic, roughness."""

    @register_to_config
    def __init__(self, latent_channels: int = 8, channels: int = 64, num_blocks: int = 2):
        super().__init__()
        self.conv_in = SparseConv3d(latent_channels, channels)
        self.blocks = nn.ModuleList(_ResBlock(channels) for _ in range(num_blocks))
        self.conv_out = SparseConv3d(channels, 5)

    def forward(self, latent: SparseTensor, return_dict: bool = True):
        x = self.conv_in(latent)
        for block in self.blocks:
            x = block(x)
        out = self.conv_out(x)
        out = out.replace(torch.sigmoid(out.feats.float()))
        return DecoderOutput(out) if return_dict else (out,)
