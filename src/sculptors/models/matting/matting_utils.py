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
    """
    Mixin that makes a segmentation network a background remover: the optional `background_remover` component
    of the image-to-3D pipelines.

    A background remover is any object with a [`~BackgroundRemoverMixin.predict_masks`] method. The mixin
    implements it on top of a `forward(pixel_values)` that returns foreground logits, handling the resize and
    the normalisation, so a port only writes the network. The model must define `input_size`, `image_mean` and
    `image_std`.
    """

    @torch.no_grad()
    def predict_masks(self, images: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        Predict the foreground mask of each image.

        The images are resized to `input_size` with antialiasing, normalised, run through the network as one batch,
        and the logits are resized back to each image's size.

        Args:
            images (`List[torch.Tensor]`):
                RGB images of shape `(3, H, W)`, in `[0, 1]`. They may have different sizes.

        Returns:
            `List[torch.Tensor]`: One mask per image, of shape `(H, W)`, in `[0, 1]`, on the CPU.
        """

        param = next(self.parameters())
        mean = torch.tensor(self.image_mean, device=param.device).view(1, 3, 1, 1)
        std = torch.tensor(self.image_std, device=param.device).view(1, 3, 1, 1)
        size = (self.input_size, self.input_size)
        # Antialiased like the PIL resize these models are trained and used with; it only matters when shrinking.
        batch = torch.cat([F.interpolate(im[None, :3].float().to(param.device), size=size, mode="bilinear", align_corners=False,
                                         antialias=True) for im in images])
        logits = self((batch - mean) / std, return_dict=False)[0].float()
        return [torch.sigmoid(F.interpolate(logits[i : i + 1], size=im.shape[1:], mode="bilinear", align_corners=False))[0, 0].cpu()
                for i, im in enumerate(images)]

    def forward(self, pixel_values: torch.Tensor, return_dict: bool = True):  # pragma: no cover - set by the model
        raise NotImplementedError
