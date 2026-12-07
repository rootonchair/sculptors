"""PatchMattingModel: a small random background remover for tests. It ships no trained weights."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models.matting.matting_utils import BackgroundRemoverMixin
from ..configuration_utils import register_to_config
from ..models.modeling_outputs import SegmentationOutput
from ..models.modeling_utils import ModelMixin


class PatchMattingModel(BackgroundRemoverMixin, ModelMixin):
    """A small conv encoder-decoder predicting foreground logits at input resolution."""

    @register_to_config
    def __init__(self, input_size: int = 256, channels: int = 32, depth: int = 3,
                 image_mean=(0.485, 0.456, 0.406), image_std=(0.229, 0.224, 0.225)):
        super().__init__()
        self.input_size, self.image_mean, self.image_std = input_size, list(image_mean), list(image_std)
        self.conv_in = nn.Conv2d(3, channels, 3, padding=1)
        self.down = nn.ModuleList(nn.Conv2d(channels, channels, 3, stride=2, padding=1) for _ in range(depth))
        self.up = nn.ModuleList(nn.Conv2d(channels * 2, channels, 3, padding=1) for _ in range(depth))
        self.conv_out = nn.Conv2d(channels, 1, 1)

    def forward(self, pixel_values: torch.Tensor, return_dict: bool = True):
        pixel_values = pixel_values.to(self.conv_in.weight.dtype)
        x = F.silu(self.conv_in(pixel_values))
        skips = []
        for down in self.down:
            skips.append(x)
            x = F.silu(down(x))
        for up in self.up:
            skip = skips.pop()
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = F.silu(up(torch.cat([x, skip], 1)))
        logits = self.conv_out(x)
        return SegmentationOutput(logits) if return_dict else (logits,)
