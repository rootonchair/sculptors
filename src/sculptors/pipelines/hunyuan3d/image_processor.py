"""Hunyuan3D image preprocessing, step for step as in ``hy3dshape.preprocessors.ImageProcessorV2`` and the DINOv2
transform of ``hy3dshape.models.conditioner``.

The original resizes with OpenCV: area interpolation into the crop, bicubic to 512. OpenCV is a dependency of the
library, so the pixels are the original's. Should it fail to import, PyTorch's area and bicubic filters (the same
bicubic kernel, a = -0.75) stand in, which differ from OpenCV's by a few levels at edges.
"""

from __future__ import annotations

from typing import List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from ...configuration_utils import register_to_config
from ...image_processor import ImageInput, ImageProcessor
from ...processing_utils import BatchFeature
from ...utils import logging

logger = logging.get_logger(__name__)


def _cv2():
    try:
        import cv2
    except ImportError:
        return None
    return cv2


def _resize(image: np.ndarray, width: int, height: int, mode: str) -> np.ndarray:
    """``cv2.resize`` with ``INTER_AREA``, ``INTER_CUBIC`` or ``INTER_NEAREST`` on a uint8 (H, W[, C]) array."""
    cv2 = _cv2()
    if cv2 is not None:
        flag = {"area": cv2.INTER_AREA, "cubic": cv2.INTER_CUBIC, "nearest": cv2.INTER_NEAREST}[mode]
        return cv2.resize(image, (width, height), interpolation=flag)
    x = torch.as_tensor(image, dtype=torch.float32)
    x = (x[..., None] if x.ndim == 2 else x).permute(2, 0, 1)[None]
    if mode == "cubic":
        y = F.interpolate(x, size=(height, width), mode="bicubic", align_corners=False)
    elif mode == "area" and (height <= x.shape[2] and width <= x.shape[3]):
        y = F.interpolate(x, size=(height, width), mode="area")
    elif mode == "nearest":
        y = F.interpolate(x, size=(height, width), mode="nearest")
    else:  # area while enlarging: OpenCV then interpolates linearly
        y = F.interpolate(x, size=(height, width), mode="bilinear", align_corners=False)
    y = y[0].permute(1, 2, 0).round().clamp(0, 255).numpy().astype(np.uint8)
    return y[..., 0] if image.ndim == 2 else y


class Hunyuan3DImageProcessor(ImageProcessor):
    """
    The image processor of Hunyuan3D. It follows the original's preprocessing step for step: the object recentred in
    a square with a border of `border_ratio` of the side, composited on white, resized to `size`; then, in the
    dtype of the image encoder, resized to `encoder_size` and normalised for DINOv2 (see
    [`~Hunyuan3DImageProcessor.encoder_input`]).

    The foreground comes from the `masks` argument of the call, else from the image's alpha channel, else the whole
    image is used and a warning says so.

    Args:
        size (`int`, *optional*, defaults to 512):
            The side of the recentred image.
        border_ratio (`float`, *optional*, defaults to 0.15):
            The empty part of the image's side around the object: the object fills `1 - border_ratio` of it,
            so the crop is `1 / (1 - border_ratio)` times the object's side, what other processors call
            `crop_scale`. Kept as the original computes it, so the pixels stay the original's.
        encoder_size (`int`, *optional*, defaults to 518):
            The side of the image encoder's input.
        image_mean (`Sequence[float]`, *optional*, defaults to `(0.485, 0.456, 0.406)`):
            The per-channel mean subtracted before the image encoder.
        image_std (`Sequence[float]`, *optional*, defaults to `(0.229, 0.224, 0.225)`):
            The per-channel standard deviation the image is divided by.
    """

    @register_to_config
    def __init__(self, size: int = 512, border_ratio: float = 0.15, encoder_size: int = 518,
                 image_mean=(0.485, 0.456, 0.406), image_std=(0.229, 0.224, 0.225)):
        pass

    def _recenter(self, rgba: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """The original's ``recenter``: uint8 (H, W, 4) -> uint8 RGB on white (S, S, 3) and mask (S, S)."""
        h_img, w_img = rgba.shape[:2]
        size = max(h_img, w_img)
        result = np.zeros((size, size, 4), dtype=np.uint8)
        rows, cols = np.nonzero(rgba[..., 3])
        if rows.size == 0:
            raise ValueError("the foreground mask is empty")
        x_min, x_max, y_min, y_max = rows.min(), rows.max(), cols.min(), cols.max()
        h, w = x_max - x_min, y_max - y_min  # the original crops [min, max): the last row and column are left out
        if h == 0 or w == 0:
            raise ValueError("the object is a single line of pixels")
        desired = int(size * (1 - self.config["border_ratio"]))
        scale = desired / max(h, w)
        h2, w2 = int(h * scale), int(w * scale)
        x2, y2 = (size - h2) // 2, (size - w2) // 2
        result[x2:x2 + h2, y2:y2 + w2] = _resize(rgba[x_min:x_max, y_min:y_max], w2, h2, "area")
        mask = result[..., 3:].astype(np.float32) / 255
        rgb = result[..., :3] * mask + np.full((size, size, 3), 255.0, dtype=np.float32) * (1 - mask)
        return rgb.clip(0, 255).astype(np.uint8), (mask[..., 0] * 255).clip(0, 255).astype(np.uint8)

    def _preprocess(self, image: ImageInput, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Process one image.

        Returns:
            `tuple`: The recentred image `(3, size, size)` in `[0, 1]` (computed as the original does, through
            `[-1, 1]`), and its mask `(size, size)` in `[0, 1]`.
        """
        rgb, alpha = self.to_tensor(image)
        if mask is not None:
            alpha = torch.as_tensor(np.asarray(mask), dtype=torch.float32).reshape(rgb.shape[1:])
        if alpha is None:
            logger.warning("image has no alpha channel and no mask was given: using the whole image as the object. "
                           "Pass an RGBA cut-out or give the pipeline a background_remover.")
            alpha = torch.ones(rgb.shape[1:])
        rgba = (torch.cat([rgb, alpha[None]], 0).permute(1, 2, 0).numpy() * 255).round().clip(0, 255).astype(np.uint8)
        rgb8, mask8 = self._recenter(rgba)
        size = self.config["size"]
        rgb8 = _resize(rgb8, size, size, "cubic")
        mask8 = _resize(mask8, size, size, "nearest")
        pixels = torch.as_tensor(rgb8).float() / 255 * 2 - 1  # the original's array_to_tensor
        pixels = (pixels - (-1)) / (1 - (-1))  # and its value_range (-1, 1) back to [0, 1]
        return pixels.permute(2, 0, 1), torch.as_tensor(mask8).float() / 255

    def preprocess(self, images: Union[ImageInput, List[ImageInput]], masks=None, return_tensors: Optional[str] = "pt",
                   dtype: Optional[torch.dtype] = None, device=None) -> BatchFeature:
        """
        Process one image or a batch.

        Args:
            images (`PIL.Image.Image`, `np.ndarray`, `torch.Tensor` or a `list` of them):
                The image or images.
            masks (`torch.Tensor` or `list`, *optional*):
                Foreground masks of shape `(H, W)` in `[0, 1]`, one per image; `None` uses the alpha channel.
            return_tensors (`str`, *optional*, defaults to `"pt"`):
                Only `"pt"` is supported.
            dtype (`torch.dtype`, *optional*):
                The dtype of the image encoder: the original computes the encoder's input in it. float32 by default.
            device (`str` or `torch.device`, *optional*):
                Where the encoder's input is computed (its resize differs slightly between devices); the CPU by default.

        Returns:
            [`BatchFeature`]: `pixel_values`, the image encoder's input `(batch_size, 3, encoder_size, encoder_size)`
            (see [`~Hunyuan3DImageProcessor.encoder_input`]); `images`, the recentred images `(batch_size, 3, size,
            size)` in `[0, 1]`; and `masks` `(batch_size, size, size)`.
        """
        out = super().preprocess(images, masks, return_tensors)
        pixels = out.pixel_values
        encoder = self.encoder_input(pixels.to(device) if device is not None else pixels, dtype or torch.float32)
        return BatchFeature(pixel_values=encoder, images=pixels, masks=out.masks)

    def encoder_input(self, pixel_values: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """
        The image encoder's input, computed in `dtype` as the original does: a bilinear resize to `encoder_size`
        and the DINOv2 normalisation. [`~Hunyuan3DImageProcessor.preprocess`] returns it as `pixel_values`.

        Args:
            pixel_values (`torch.Tensor` of shape `(batch_size, 3, size, size)`):
                Recentred images in `[0, 1]`, the `images` of the processor's output.
            dtype (`torch.dtype`):
                The dtype of the image encoder.

        Returns:
            `torch.Tensor` of shape `(batch_size, 3, encoder_size, encoder_size)`.
        """
        cfg = self.config
        # The original casts to the encoder's dtype first; torchvision then resizes half-precision tensors in float32
        # and casts the result back.
        x = pixel_values.to(dtype).float()
        n = cfg["encoder_size"]
        try:
            x = F.interpolate(x, size=(n, n), mode="bilinear", align_corners=False, antialias=True)
        except (RuntimeError, NotImplementedError):  # no antialiased kernel on this device: the same when enlarging
            x = F.interpolate(x, size=(n, n), mode="bilinear", align_corners=False)
        x = x.to(dtype)
        top = (x.shape[-1] - n) // 2
        x = x[..., top:top + n, top:top + n]
        mean = torch.tensor(cfg["image_mean"], dtype=dtype, device=x.device).view(1, 3, 1, 1)
        std = torch.tensor(cfg["image_std"], dtype=dtype, device=x.device).view(1, 3, 1, 1)
        return (x - mean) / std
