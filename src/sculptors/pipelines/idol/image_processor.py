"""IDOL image preprocessing, step for step as ``idol.preprocess.preprocess_image``, with the same PIL operations so
the pixels are the original's."""

from __future__ import annotations

from typing import List, Optional, Tuple, Union

import numpy as np
import PIL.Image
import PIL.ImageFilter
import torch

from ...configuration_utils import register_to_config
from ...image_processor import ImageInput, ImageProcessor
from ...processing_utils import BatchFeature
from ...utils import logging

logger = logging.get_logger(__name__)


def has_real_alpha(image: PIL.Image.Image) -> bool:
    """Whether an image has an alpha channel that masks something (as the original: RGBA with a pixel below 255)."""
    return image.mode == "RGBA" and int(np.asarray(image.getchannel(3)).min()) < 255


class IdolImageProcessor(ImageProcessor):
    """
    The image processor of IDOL, following the original: the image resized so its short side is `size`, its
    alpha eroded by one pixel, a square of `crop_margin` times the object's bounding box cropped around the object,
    resized to `size` and composited on black.

    The mask comes from the `masks` argument of the call (computed on the image after
    [`~IdolImageProcessor.resize`]), else from a real alpha channel, else the whole image is used and a warning
    says so.

    Args:
        size (`int`, *optional*, defaults to 1024):
            The side of the output, and the short side the image is first resized to.
        crop_margin (`float`, *optional*, defaults to 1.2):
            The side of the crop over the larger side of the object's bounding box: the original's 1.2 for
            renders and generated images (`mode="synthetic"`), 1.7 for photos (`mode="real"`).
        image_mean (`Sequence[float]`, *optional*, defaults to `(0.485, 0.456, 0.406)`):
            The per-channel mean subtracted before the image encoder (see [`~IdolImageProcessor.encoder_input`]).
        image_std (`Sequence[float]`, *optional*, defaults to `(0.229, 0.224, 0.225)`):
            The per-channel standard deviation the image is divided by before the image encoder.
    """

    @register_to_config
    def __init__(self, size: int = 1024, crop_margin: float = 1.2, image_mean=(0.485, 0.456, 0.406),
                 image_std=(0.229, 0.224, 0.225)):
        pass

    def encoder_input(self, pixel_values: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """
        The image encoder's input, as the original computes it: normalised in float32, then cast to `dtype`.

        Args:
            pixel_values (`torch.Tensor` of shape `(batch_size, 3, size, size)`):
                What the processor returned, in `[0, 1]`.
            dtype (`torch.dtype`):
                The dtype of the image encoder.

        Returns:
            `torch.Tensor` of the shape of `pixel_values`.
        """
        mean = torch.tensor(self.config["image_mean"], device=pixel_values.device).view(1, 3, 1, 1)
        std = torch.tensor(self.config["image_std"], device=pixel_values.device).view(1, 3, 1, 1)
        return ((pixel_values.float() - mean) / std).to(dtype)

    @staticmethod
    def to_pil(image: ImageInput) -> PIL.Image.Image:
        """An image as a PIL image, RGBA when it has an alpha channel, RGB otherwise."""
        if isinstance(image, PIL.Image.Image):
            if image.mode in ("RGB", "RGBA"):
                return image
            has_alpha = image.mode in ("LA", "PA") or "transparency" in image.info
            return image.convert("RGBA" if has_alpha else "RGB")
        rgb, alpha = ImageProcessor.to_tensor(image)
        arr = torch.cat([rgb, alpha[None]]) if alpha is not None else rgb
        arr = (arr.permute(1, 2, 0).numpy() * 255).round().clip(0, 255).astype(np.uint8)
        return PIL.Image.fromarray(arr, "RGBA" if alpha is not None else "RGB")

    def resize(self, image: ImageInput) -> PIL.Image.Image:
        """
        The first step: resize so the short side is `size` (Lanczos). A background remover runs on this image.

        Returns:
            `PIL.Image.Image`: RGBA or RGB.
        """
        image = self.to_pil(image)
        width, height = image.size
        scale = self.config["size"] / min(width, height)
        return image.resize((max(1, int(round(width * scale))), max(1, int(round(height * scale)))), PIL.Image.LANCZOS)

    def _preprocess(self, image: ImageInput, mask=None, crop_margin: Optional[float] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Process one image.

        Args:
            image (`PIL.Image.Image`, `np.ndarray` or `torch.Tensor`):
                The image.
            mask (`PIL.Image.Image` or `torch.Tensor`, *optional*):
                The foreground of the resized image ([`~IdolImageProcessor.resize`]): a uint8 `"L"` image, or a
                tensor `(H, W)` in `[0, 1]`.
            crop_margin (`float`, *optional*):
                Overrides the configured `crop_margin`.

        Returns:
            `tuple`: The image `(3, size, size)` in `[0, 1]` and its mask `(size, size)` in `[0, 1]`.
        """
        size = self.config["size"]
        margin = self.config["crop_margin"] if crop_margin is None else crop_margin
        image = self.resize(image)  # a no-op on an image that is already resized
        if mask is not None:
            if not isinstance(mask, PIL.Image.Image):
                arr = (torch.as_tensor(np.asarray(mask), dtype=torch.float32).clamp(0, 1) * 255).round().to(torch.uint8)
                mask = PIL.Image.fromarray(arr.numpy(), "L")
            if mask.size != image.size:
                raise ValueError(f"the mask is {mask.size}, the resized image {image.size}: masks are of resized images")
            image = image.convert("RGB")
            image.putalpha(mask)
        elif not has_real_alpha(image):
            logger.warning("image has no alpha channel and no mask was given: using the whole image as the object. "
                           "Pass an RGBA cut-out or give the pipeline a background_remover.")
            image = image.convert("RGBA")
        image.putalpha(image.getchannel(3).filter(PIL.ImageFilter.MinFilter(3)))  # no background-coloured fringe
        alpha = np.array(image.getchannel(3))
        ys, xs = np.nonzero(alpha)
        if len(xs) == 0:
            raise ValueError("no object found in the image (the alpha channel is empty)")
        left, top, right, bottom = xs.min(), ys.min(), xs.max(), ys.max()
        center_x, center_y = (left + right) / 2, (top + bottom) / 2
        half = max(right - left, bottom - top) / 2 * margin
        image = image.crop([int(center_x - half), int(center_y - half), int(center_x + half), int(center_y + half)])
        image = image.resize((size, size), PIL.Image.LANCZOS)
        composite = PIL.Image.new("RGB", (size, size), (0, 0, 0))
        composite.paste(image, mask=image.split()[3])
        pixels = torch.from_numpy(np.array(composite)).permute(2, 0, 1).float().div(255.0)
        return pixels, torch.from_numpy(np.array(image.getchannel(3))).float().div(255.0)

    def preprocess(self, images: Union[ImageInput, List[ImageInput]], masks=None, crop_margin: Optional[float] = None,
                   return_tensors: Optional[str] = "pt", dtype: Optional[torch.dtype] = None, device=None) -> BatchFeature:
        """
        Process one image or a batch.

        Args:
            images (`PIL.Image.Image`, `np.ndarray`, `torch.Tensor` or a `list` of them):
                The image or images.
            masks (`list`, *optional*):
                One foreground mask per image, of the resized image (see `_preprocess`), or `None` to use the
                image's alpha channel.
            crop_margin (`float`, *optional*):
                Overrides the configured `crop_margin`.
            return_tensors (`str`, *optional*, defaults to `"pt"`):
                Only `"pt"` is supported.
            dtype (`torch.dtype`, *optional*):
                The dtype of the image encoder, which its input is cast to. float32 by default.
            device (`str` or `torch.device`, *optional*):
                Where the encoder's input is computed; the CPU by default.

        Returns:
            [`BatchFeature`]: `pixel_values`, the DINOv3 input `(batch_size, 3, size, size)` (see
            [`~IdolImageProcessor.encoder_input`]); `images`, the processed images in `[0, 1]`, which the FLUX.2
            VAE reads; and `masks` `(batch_size, size, size)`.
        """
        self._check_return_tensors(return_tensors)
        images = self.as_list(images)
        masks = [None] * len(images) if masks is None else list(masks)
        if len(masks) != len(images):
            raise ValueError(f"got {len(images)} image(s) and {len(masks)} mask(s)")
        pixels, alphas = zip(*(self._preprocess(im, m, crop_margin) for im, m in zip(images, masks)))
        pixels = torch.stack(pixels)
        encoder = self.encoder_input(pixels.to(device) if device is not None else pixels, dtype or torch.float32)
        return BatchFeature(pixel_values=encoder, images=pixels, masks=torch.stack(alphas))
