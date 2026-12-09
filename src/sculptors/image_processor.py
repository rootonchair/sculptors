"""ImageProcessor: foreground mask, crop, resize, normalise. No weights."""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import PIL.Image
import torch
import torch.nn.functional as F

from .configuration_utils import register_to_config
from .processing_utils import BatchFeature, BaseProcessor

ImageInput = Union[PIL.Image.Image, np.ndarray, torch.Tensor]


class ImageProcessor(BaseProcessor):
    """
    Turns raw images into the tensors an image-conditioned model was trained on. It holds a config and no
    weights.

    The steps are: find the foreground, crop to it with `crop_padding`, composite on `background_color`, resize
    to `size`, and normalise. The foreground mask is, in order of preference: the `masks` argument of the call,
    the image's own alpha channel, or the whole image. Pipelines get `masks` from their `background_remover`
    component.

    Args:
        size (`int`, *optional*, defaults to 224):
            The side of the output in pixels.
        background (`str`, *optional*, defaults to `"auto"`):
            `"auto"` uses a mask when there is one. `"none"` ignores every mask and uses the whole image.
        crop_padding (`float`, *optional*, defaults to 0.1):
            The margin left on each side of the object, as a fraction of its larger side: the crop is
            `1 + 2 * crop_padding` times the object's side, what other processors call `crop_scale`.
        background_color (`float`, *optional*, defaults to 0.0):
            The value the background is filled with, in `[0, 1]`.
        image_mean (`Sequence[float]`, *optional*, defaults to `(0.5, 0.5, 0.5)`):
            The per-channel mean subtracted from the image.
        image_std (`Sequence[float]`, *optional*, defaults to `(0.5, 0.5, 0.5)`):
            The per-channel standard deviation the image is divided by.
    """

    @register_to_config
    def __init__(self, size: int = 224, background: str = "auto", crop_padding: float = 0.1,
                 background_color: float = 0.0, image_mean: Sequence[float] = (0.5, 0.5, 0.5),
                 image_std: Sequence[float] = (0.5, 0.5, 0.5)):
        super().__init__()

    @staticmethod
    def as_list(images: Union[ImageInput, List[ImageInput]]) -> List[ImageInput]:
        """
        Args:
            images (an image or a `list` of images):
                One image, a list, or a tensor of shape `(batch_size, 3, H, W)`.

        Returns:
            `list`: The images as a list.
        """

        if isinstance(images, torch.Tensor) and images.ndim == 4:
            return list(images)
        return list(images) if isinstance(images, (list, tuple)) else [images]

    @staticmethod
    def to_tensor(image: ImageInput) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Convert any supported image to a tensor.

        Args:
            image (`PIL.Image.Image`, `np.ndarray` or `torch.Tensor`):
                A PIL image, an array of shape `(H, W, C)` (uint8, or float in `[0, 1]`), or a tensor of shape
                `(C, H, W)` in `[0, 1]`.

        Returns:
            `tuple`: The RGB image of shape `(3, H, W)` in `[0, 1]`, and its alpha channel of shape `(H, W)`, or
            `None` when the image has none.
        """
        if isinstance(image, PIL.Image.Image):
            has_alpha = image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info
            arr = torch.as_tensor(np.asarray(image.convert("RGBA" if has_alpha else "RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1)
        elif isinstance(image, np.ndarray):
            arr = torch.as_tensor(image.astype(np.float32) / (255.0 if image.dtype == np.uint8 else 1.0)).permute(2, 0, 1)
        elif isinstance(image, torch.Tensor):
            arr = image.detach().float().cpu()
        else:
            raise TypeError(f"unsupported image type {type(image).__name__}")
        return arr[:3], (arr[3] if arr.shape[0] == 4 else None)

    def _preprocess(self, image: ImageInput, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Process one image.

        Args:
            image (`PIL.Image.Image`, `np.ndarray` or `torch.Tensor`):
                The image.
            mask (`torch.Tensor` of shape `(H, W)`, *optional*):
                The foreground mask in `[0, 1]`. Without it the image's alpha channel is used.

        Returns:
            `tuple`: The pixel values of shape `(3, size, size)`, and the foreground mask of shape
            `(size, size)` after the crop and resize.
        """

        cfg = self.config
        rgb, alpha = self.to_tensor(image)
        if mask is not None:
            alpha = torch.as_tensor(np.asarray(mask), dtype=torch.float32).reshape(rgb.shape[1:])
        if alpha is None or cfg["background"] == "none":
            alpha = torch.ones(rgb.shape[1:])
        rgba = torch.cat([rgb, alpha[None]], 0)
        fg = (alpha > 0.5).nonzero()
        if fg.numel() and not bool((alpha > 0.5).all()):
            (y0, x0), (y1, x1) = fg.min(0).values.tolist(), fg.max(0).values.tolist()
            side = max(y1 - y0 + 1, x1 - x0 + 1) * (1 + 2 * cfg["crop_padding"])
            cy, cx = (y0 + y1 + 1) / 2, (x0 + x1 + 1) / 2
        else:  # nothing to crop to: centre square
            side = min(rgb.shape[1:])
            cy, cx = rgb.shape[1] / 2, rgb.shape[2] / 2
        # Square crop (padding outside the image with background) and resize, in one resampling pass.
        lin = (torch.arange(cfg["size"]) + 0.5) / cfg["size"] * side - side / 2
        gy = (cy + lin) / rgb.shape[1] * 2 - 1
        gx = (cx + lin) / rgb.shape[2] * 2 - 1
        grid = torch.stack(torch.meshgrid(gy, gx, indexing="ij")[::-1], -1)[None]
        # Border padding keeps edge pixels at full value; whatever lies outside the image is background.
        out = F.grid_sample(rgba[None], grid, mode="bilinear", padding_mode="border", align_corners=False)[0]
        inside = (grid[0].abs() <= 1).all(-1)
        rgb, alpha = out[:3], out[3:].clamp(0, 1) * inside
        rgb = rgb * alpha + cfg["background_color"] * (1 - alpha)
        mean, std = torch.tensor(cfg["image_mean"]).view(3, 1, 1), torch.tensor(cfg["image_std"]).view(3, 1, 1)
        return (rgb - mean) / std, alpha

    def preprocess(self, images: Union[ImageInput, List[ImageInput]], masks=None, return_tensors: Optional[str] = "pt") -> BatchFeature:
        """
        Process one image or a batch.

        Args:
            images (`PIL.Image.Image`, `np.ndarray`, `torch.Tensor` or a `list` of them):
                The image or images.
            masks (`torch.Tensor` or `list`, *optional*):
                Foreground masks of shape `(H, W)` in `[0, 1]`, one per image. An entry of `None` falls back to
                that image's alpha channel.
            return_tensors (`str`, *optional*, defaults to `"pt"`):
                The framework of the returned tensors. Only `"pt"` is supported.

        Returns:
            [`BatchFeature`]: `pixel_values` of shape `(batch_size, 3, size, size)` and `masks` of shape
            `(batch_size, size, size)`.
        """
        self._check_return_tensors(return_tensors)
        images = self.as_list(images)
        if masks is None:
            masks = [None] * len(images)
        elif not isinstance(masks, (list, tuple)):
            masks = [masks]
        if len(masks) != len(images):
            raise ValueError(f"got {len(images)} image(s) and {len(masks)} mask(s)")
        pixels, alphas = zip(*(self._preprocess(im, m) for im, m in zip(images, masks)))
        return BatchFeature(pixel_values=torch.stack(pixels), masks=torch.stack(alphas))
