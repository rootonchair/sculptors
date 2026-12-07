"""TRELLIS.2 image preprocessing, step for step as in the original repo.

The original does it in two places: ``Trellis2ImageTo3DPipeline.preprocess_image``
(shrink to 1024, square crop around the object, premultiply by alpha on black) and
its DINOv3 wrapper (Lanczos resize to the conditioning size, normalise).
"""

from __future__ import annotations

import warnings
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import PIL.Image
import torch

from ...processors.image_processing import ImageInput, ImageProcessor
from ...processors.processing_utils import BatchFeature


class Trellis2ImageProcessor(ImageProcessor):
    """
    The image processor of TRELLIS.2 and Pixal3D. It follows the original's preprocessing: the object on black,
    a square crop around it, a Lanczos resize, and ImageNet normalisation.

    The foreground comes from the `masks` argument of the call, else from the image's alpha channel when that
    is not opaque everywhere, else the whole image is used and a warning says so. The models are conditioned at
    two image sizes, so the call takes `size`.

    Args:
        size (`int`, *optional*, defaults to 512):
            The default side of the output in pixels. The call can override it.
        max_image_size (`int`, *optional*, defaults to 1024):
            Larger images are downscaled to this size on their longer side before cropping.
        alpha_threshold (`float`, *optional*, defaults to 0.8):
            The alpha above which a pixel counts as the object when the crop is computed.
        background (`str`, *optional*, defaults to `"auto"`):
            `"auto"` uses a mask when there is one. `"none"` ignores every mask and uses the whole image.
        image_mean (`Sequence[float]`, *optional*, defaults to `(0.485, 0.456, 0.406)`):
            The per-channel mean subtracted from the image.
        image_std (`Sequence[float]`, *optional*, defaults to `(0.229, 0.224, 0.225)`):
            The per-channel standard deviation the image is divided by.
        crop_scale (`float`, *optional*, defaults to 1.0):
            The side of the crop relative to the object's larger side: 1 for TRELLIS.2, 1.1 for Pixal3D.
    """

    def __init__(self, size: int = 512, max_image_size: int = 1024, alpha_threshold: float = 0.8, background: str = "auto",
                 image_mean: Sequence[float] = (0.485, 0.456, 0.406), image_std: Sequence[float] = (0.229, 0.224, 0.225),
                 crop_scale: float = 1.0):
        self.register_to_config(size=size, max_image_size=max_image_size, alpha_threshold=alpha_threshold, background=background,
                                image_mean=list(image_mean), image_std=list(image_std), crop_scale=crop_scale)

    def prepare(self, image: ImageInput, mask: Optional[torch.Tensor] = None) -> PIL.Image.Image:
        """
        Crop an image to its object, before the resize.

        Args:
            image (`PIL.Image.Image`, `np.ndarray` or `torch.Tensor`):
                The image.
            mask (`torch.Tensor` of shape `(H, W)`, *optional*):
                The foreground mask in `[0, 1]`. Without it the image's alpha channel is used.

        Returns:
            `PIL.Image.Image`: The cropped RGB image the encoder sees: the object multiplied by its alpha, on black.
        """
        cfg = self.config
        rgb, alpha = self.to_tensor(image)
        if mask is not None:
            alpha = torch.as_tensor(np.asarray(mask), dtype=torch.float32).reshape(rgb.shape[1:])
        if cfg["background"] == "none" or (alpha is not None and bool((alpha >= 1).all())):
            alpha = None
        if alpha is None:
            if cfg["background"] != "none":
                warnings.warn("image has no usable alpha channel and no mask was given: using the whole image as the "
                              "object. Pass an RGBA cut-out or give the pipeline a background_remover.", stacklevel=3)
            alpha = torch.ones(rgb.shape[1:])
        rgba = torch.cat([rgb, alpha[None]]).permute(1, 2, 0).numpy()
        pil = PIL.Image.fromarray((rgba * 255).round().astype(np.uint8), "RGBA")
        scale = min(1.0, cfg["max_image_size"] / max(pil.size))
        if scale < 1:
            pil = pil.resize((int(pil.width * scale), int(pil.height * scale)), PIL.Image.LANCZOS)
        ys, xs = np.nonzero(np.asarray(pil)[..., 3] > cfg["alpha_threshold"] * 255)
        if not len(xs):
            raise ValueError("the foreground mask is empty")
        x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
        cx, cy, half = (x0 + x1) / 2, (y0 + y1) / 2, int(max(x1 - x0, y1 - y0) * cfg.get("crop_scale", 1.0)) // 2
        arr = np.asarray(pil.crop((cx - half, cy - half, cx + half, cy + half))).astype(np.float32) / 255
        return PIL.Image.fromarray((arr[..., :3] * arr[..., 3:4] * 255).astype(np.uint8))

    def _preprocess(self, image: ImageInput, mask: Optional[torch.Tensor] = None, size: Optional[int] = None
                   ) -> Tuple[torch.Tensor, torch.Tensor]:
        cfg = self.config
        size = size or cfg["size"]
        arr = np.asarray(self.prepare(image, mask).resize((size, size), PIL.Image.LANCZOS)).astype(np.float32) / 255
        pixels = torch.as_tensor(arr).permute(2, 0, 1)
        mean, std = torch.tensor(cfg["image_mean"]).view(3, 1, 1), torch.tensor(cfg["image_std"]).view(3, 1, 1)
        return (pixels - mean) / std, (pixels.amax(0) > 0).float()

    def preprocess(self, images: Union[ImageInput, List[ImageInput]], masks=None, return_tensors: Optional[str] = "pt",
                 size: Optional[int] = None) -> BatchFeature:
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
            size (`int`, *optional*):
                The side of the output in pixels, in place of the configured one.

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
        pixels, alphas = zip(*(self._preprocess(im, m, size) for im, m in zip(images, masks)))
        return BatchFeature(pixel_values=torch.stack(pixels), masks=torch.stack(alphas))
