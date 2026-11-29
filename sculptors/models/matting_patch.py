"""Background removers: the ``background_remover`` pipeline component.

The contract is one method::

    predict_masks(images: list of (3, H, W) float tensors in [0, 1]) -> list of (H, W) float masks in [0, 1]

``BackgroundRemoverMixin`` implements it on top of ``forward(pixel_values) ->
(B, 1, h, w) foreground logits``, handling resize and normalisation, so a port
(e.g. BiRefNet) only writes the network. ``PatchMattingModel`` is the small
reference network of the SparseFlow family; it ships no trained weights.
"""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from .modeling_utils import ModelMixin


class BackgroundRemoverMixin:
    """Expects ``self.input_size``, ``self.image_mean``, ``self.image_std`` and a logits ``forward``."""

    @torch.no_grad()
    def predict_masks(self, images: List[torch.Tensor]) -> List[torch.Tensor]:
        param = next(self.parameters())
        mean = torch.tensor(self.image_mean, device=param.device).view(1, 3, 1, 1)
        std = torch.tensor(self.image_std, device=param.device).view(1, 3, 1, 1)
        size = (self.input_size, self.input_size)
        # Antialiased like the PIL resize these models are trained and used with; it only matters when shrinking.
        batch = torch.cat([F.interpolate(im[None, :3].float().to(param.device), size=size, mode="bilinear", align_corners=False,
                                         antialias=True) for im in images])
        logits = self((batch - mean) / std).float()
        return [torch.sigmoid(F.interpolate(logits[i : i + 1], size=im.shape[1:], mode="bilinear", align_corners=False))[0, 0].cpu()
                for i, im in enumerate(images)]

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:  # pragma: no cover - set by the model
        raise NotImplementedError


class PatchMattingModel(BackgroundRemoverMixin, ModelMixin):
    """A small conv encoder-decoder predicting foreground logits at input resolution."""

    def __init__(self, input_size: int = 256, channels: int = 32, depth: int = 3,
                 image_mean=(0.485, 0.456, 0.406), image_std=(0.229, 0.224, 0.225)):
        super().__init__()
        self.input_size, self.image_mean, self.image_std = input_size, list(image_mean), list(image_std)
        self.conv_in = nn.Conv2d(3, channels, 3, padding=1)
        self.down = nn.ModuleList(nn.Conv2d(channels, channels, 3, stride=2, padding=1) for _ in range(depth))
        self.up = nn.ModuleList(nn.Conv2d(channels * 2, channels, 3, padding=1) for _ in range(depth))
        self.conv_out = nn.Conv2d(channels, 1, 1)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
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
        return self.conv_out(x)
