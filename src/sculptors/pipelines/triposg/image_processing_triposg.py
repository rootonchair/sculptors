"""TripoSG image preprocessing, step for step as in the original repo.

The original does this in two places: ``scripts/image_process.py`` (composite on
white, crop to the object, pad to a square) and the DINOv2 ``BitImageProcessor``
(bicubic resize of the short side to 256, centre crop 224, normalise).
"""

from __future__ import annotations

import warnings
from typing import Optional, Sequence, Tuple

import numpy as np
import PIL.Image
import torch
import torch.nn.functional as F

from ...processors.image_processing import ImageInput, ImageProcessor


class TripoSGImageProcessor(ImageProcessor):
    """
    The image processor of TripoSG. It follows the original's preprocessing step for step: the object on a flat
    background, a padded square crop, a bicubic resize of the short side, a centre crop, and normalisation.

    The foreground comes from the `masks` argument of the call (binarised at 0.5), else from the image's alpha
    channel when that has both clearly transparent and clearly opaque regions, else the whole image is used and
    a warning says so.

    Two things differ from the original. A mask from a background remover is used as given, where the original
    also thresholds it, drops components under 200 pixels and crops to the largest one. And images over 2000
    pixels are not downscaled first.

    Args:
        size (`int`, *optional*, defaults to 224):
            The side of the centre crop, and of the output, in pixels.
        resize_shortest_edge (`int`, *optional*, defaults to 256):
            The size the shorter side is resized to before the centre crop.
        background (`str`, *optional*, defaults to `"auto"`):
            `"auto"` uses a mask when there is one. `"none"` ignores every mask and uses the whole image.
        crop_padding (`float`, *optional*, defaults to 0.1):
            The margin left around the object, as a fraction of its larger side.
        background_color (`float`, *optional*, defaults to 1.0):
            The value the background is filled with: white.
        image_mean (`Sequence[float]`, *optional*, defaults to `(0.485, 0.456, 0.406)`):
            The per-channel mean subtracted from the image.
        image_std (`Sequence[float]`, *optional*, defaults to `(0.229, 0.224, 0.225)`):
            The per-channel standard deviation the image is divided by.
    """

    def __init__(self, size: int = 224, resize_shortest_edge: int = 256, background: str = "auto", crop_padding: float = 0.1,
                 background_color: float = 1.0, image_mean: Sequence[float] = (0.485, 0.456, 0.406),
                 image_std: Sequence[float] = (0.229, 0.224, 0.225)):
        self.register_to_config(size=size, resize_shortest_edge=resize_shortest_edge, background=background,
                                crop_padding=crop_padding, background_color=background_color,
                                image_mean=list(image_mean), image_std=list(image_std))

    @staticmethod
    def _valid_alpha(alpha: torch.Tensor, min_ratio: float = 0.01) -> bool:
        """At least 1% of the pixels nearly transparent and 1% nearly opaque (the original's 20-bin histogram test)."""
        a8 = (alpha * 255).round()
        return bool((a8 <= 12).float().mean() >= min_ratio and (a8 >= 244).float().mean() >= min_ratio)

    def _resize_crop(self, image: torch.Tensor) -> np.ndarray:
        """(C, H, W) float in [0, 1] -> uint8 (size, size, C): truncate to 8 bits, PIL bicubic resize, centre crop."""
        cfg = self.config
        arr = (image.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        pil = PIL.Image.fromarray(arr[..., 0] if arr.shape[-1] == 1 else arr)
        w, h = pil.size
        short, long = min(w, h), max(w, h)
        new_long = int(cfg["resize_shortest_edge"] * long / short)
        new_w, new_h = (cfg["resize_shortest_edge"], new_long) if w <= h else (new_long, cfg["resize_shortest_edge"])
        out = np.asarray(pil.resize((new_w, new_h), resample=PIL.Image.BICUBIC))
        top, left = (new_h - cfg["size"]) // 2, (new_w - cfg["size"]) // 2
        return out[top:top + cfg["size"], left:left + cfg["size"]]

    def _preprocess(self, image: ImageInput, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        cfg = self.config
        rgb, alpha = self.to_tensor(image)
        height, width = rgb.shape[1:]
        if cfg["background"] == "none":
            alpha = None
        elif mask is not None:
            alpha = (torch.as_tensor(np.asarray(mask), dtype=torch.float32).reshape(height, width) > 0.5).float()
        elif alpha is not None and not self._valid_alpha(alpha):
            alpha = None
        if alpha is None:
            if cfg["background"] != "none":
                warnings.warn("image has no usable alpha channel and no mask was given: using the whole image as the "
                              "object. Pass an RGBA cut-out or give the pipeline a background_remover.", stacklevel=3)
            alpha = torch.ones(height, width)
        fg = (alpha > 0).nonzero()
        if not fg.numel():
            raise ValueError("the foreground mask is empty")
        (y, x), (y1, x1) = fg.min(0).values.tolist(), fg.max(0).values.tolist()
        w, h = x1 - x + 1, y1 - y + 1
        bg = cfg["background_color"]
        rgb = rgb * alpha[None] + bg * (1 - alpha[None])
        # Pad the crop to a square: crop_padding of the long side all round, the short side centred.
        if w > h:
            pad_x = int(w * cfg["crop_padding"])
            pad_y = int(pad_x + (w - h) / 2)
        else:
            pad_y = int(h * cfg["crop_padding"])
            pad_x = int(pad_y + (h - w) / 2)
        pad = (pad_x, pad_x, pad_y, pad_y)
        rgb = F.pad(rgb[:, y:y + h, x:x + w], pad, value=bg)
        alpha = F.pad(alpha[None, y:y + h, x:x + w], pad, value=0.0)

        pixels = self._resize_crop(rgb).astype(np.float64) / 255.0
        pixels = (pixels - np.asarray(cfg["image_mean"])) / np.asarray(cfg["image_std"])
        pixels = torch.as_tensor(pixels.astype(np.float32)).permute(2, 0, 1)
        return pixels, torch.as_tensor(self._resize_crop(alpha).astype(np.float32) / 255.0)
