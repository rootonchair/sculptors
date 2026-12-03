"""Background removers: the ``background_remover`` pipeline component.

The contract is one method::

    predict_masks(images: list of (3, H, W) float tensors in [0, 1]) -> list of (H, W) float masks in [0, 1]

``BackgroundRemoverMixin`` implements it on top of ``forward(pixel_values) ->
(B, 1, h, w) foreground logits``, handling resize and normalisation, so a port
(e.g. BiRefNet) only writes the network.
"""

from __future__ import annotations

from typing import List

import torch
import torch.nn.functional as F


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
