"""TRELLIS.2 decoders. So far: the sparse-structure decoder (dense 3D convolutions, latent 16^3 -> occupancy 64^3).

Port of ``SparseStructureDecoder`` from https://github.com/microsoft/TRELLIS.2 (MIT);
TRELLIS.2 reuses the checkpoint released with TRELLIS (``microsoft/TRELLIS-image-large``).
Parameter names match the original checkpoint.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .modeling_utils import ModelMixin


class _ChannelLayerNorm(nn.LayerNorm):
    """Layer norm over the channel axis of (B, C, D, H, W), computed in float32."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.layer_norm(x.float().movedim(1, -1), self.normalized_shape, self.weight.float(), self.bias.float(), self.eps)
        return y.movedim(-1, 1).to(x.dtype)


class _ResBlock3d(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.norm1, self.norm2 = _ChannelLayerNorm(channels), _ChannelLayerNorm(channels)
        self.conv1 = nn.Conv3d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        return x + self.conv2(F.silu(self.norm2(h)))


class _Upsample3d(nn.Module):
    """Convolution to 8x the channels, then a 3D pixel shuffle to twice the resolution."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels * 8, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        b, c, d, h, w = x.shape
        x = x.reshape(b, c // 8, 2, 2, 2, d, h, w).permute(0, 1, 5, 2, 6, 3, 7, 4)
        return x.reshape(b, c // 8, d * 2, h * 2, w * 2)


class Trellis2StructureDecoder(ModelMixin):
    """Structure latent (B, latent_channels, R, R, R) -> occupancy logits (B, 1, 4R, 4R, 4R); positive means occupied."""

    def __init__(self, out_channels: int = 1, latent_channels: int = 8, num_res_blocks: int = 2,
                 channels: Sequence[int] = (512, 128, 32), num_res_blocks_middle: int = 2):
        super().__init__()
        self.latent_channels = latent_channels
        self.input_layer = nn.Conv3d(latent_channels, channels[0], 3, padding=1)
        self.middle_block = nn.Sequential(*[_ResBlock3d(channels[0]) for _ in range(num_res_blocks_middle)])
        blocks = []
        for i, ch in enumerate(channels):
            blocks += [_ResBlock3d(ch) for _ in range(num_res_blocks)]
            if i < len(channels) - 1:
                blocks.append(_Upsample3d(ch, channels[i + 1]))
        self.blocks = nn.ModuleList(blocks)
        self.out_layer = nn.Sequential(_ChannelLayerNorm(channels[-1]), nn.SiLU(), nn.Conv3d(channels[-1], out_channels, 3, padding=1))

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        h = self.middle_block(self.input_layer(latents.to(self.input_layer.weight.dtype)))
        for block in self.blocks:
            h = block(h)
        return self.out_layer(h)
