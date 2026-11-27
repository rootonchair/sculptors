"""ImageProcessor: foreground mask, crop, resize, normalise. No weights."""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import PIL.Image
import torch
import torch.nn.functional as F

from .processing_utils import BatchFeature, ProcessorMixin

ImageInput = Union[PIL.Image.Image, np.ndarray, torch.Tensor]


class ImageProcessor(ProcessorMixin):
    """Turns raw images into the tensors an image-conditioned model was trained on.

    Steps: foreground mask -> crop to the object with ``crop_padding`` -> composite
    on ``background_color`` -> resize to ``size`` -> normalise with ``image_mean`` / ``image_std``.

    The processor holds no model. The foreground mask is, in order: the ``masks``
    argument, the image's own alpha channel, or the whole image. Pipelines get
    ``masks`` from their ``background_remover`` component; ``background="none"``
    ignores every mask.
    """

    def __init__(self, size: int = 224, background: str = "auto", crop_padding: float = 0.1,
                 background_color: float = 0.0, image_mean: Sequence[float] = (0.5, 0.5, 0.5),
                 image_std: Sequence[float] = (0.5, 0.5, 0.5)):
        self.register_to_config(size=size, background=background, crop_padding=crop_padding,
                                background_color=background_color, image_mean=list(image_mean), image_std=list(image_std))

    @staticmethod
    def as_list(images: Union[ImageInput, List[ImageInput]]) -> List[ImageInput]:
        if isinstance(images, torch.Tensor) and images.ndim == 4:
            return list(images)
        return list(images) if isinstance(images, (list, tuple)) else [images]

    @staticmethod
    def to_tensor(image: ImageInput) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Any supported input -> RGB (3, H, W) float in [0, 1], and its alpha (H, W) when it has one."""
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

    def preprocess(self, image: ImageInput, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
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

    def __call__(self, images: Union[ImageInput, List[ImageInput]], masks=None, return_tensors: Optional[str] = "pt") -> BatchFeature:
        """
        Args:
            images: one image or a list (PIL, HWC array, CHW tensor in [0, 1]).
            masks: optional foreground mask(s), (H, W) in [0, 1], one per image; ``None`` entries fall back to alpha.
        """
        self._check_return_tensors(return_tensors)
        images = self.as_list(images)
        if masks is None:
            masks = [None] * len(images)
        elif not isinstance(masks, (list, tuple)):
            masks = [masks]
        if len(masks) != len(images):
            raise ValueError(f"got {len(images)} image(s) and {len(masks)} mask(s)")
        pixels, alphas = zip(*(self.preprocess(im, m) for im, m in zip(images, masks)))
        return BatchFeature(pixel_values=torch.stack(pixels), masks=torch.stack(alphas))
