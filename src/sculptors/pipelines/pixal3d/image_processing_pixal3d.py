"""Pixal3D image preprocessing: that of TRELLIS.2 with a wider crop, as in the original repo."""

from __future__ import annotations

from typing import Sequence

from ...configuration_utils import register_to_config
from ..trellis2.image_processing_trellis2 import Trellis2ImageProcessor


class Pixal3DImageProcessor(Trellis2ImageProcessor):
    """
    Image processor of [`Pixal3DPipeline`]. It holds a config and no weights.

    The steps are those of [`Trellis2ImageProcessor`]: the object on black, a square crop, and a Lanczos resize.
    Pixal3D crops 10% wider around the object, which leaves the margin its camera model expects; that is the
    only difference, and the default of `crop_scale` here.

    Args:
        size (`int`, *optional*, defaults to 512):
            The side of the output in pixels. The call takes another size, since the model is conditioned on the
            image at 512 and at 1024.
        max_image_size (`int`, *optional*, defaults to 1024):
            Larger images are scaled down to this side before the crop.
        alpha_threshold (`float`, *optional*, defaults to 0.8):
            The alpha value above which a pixel belongs to the object.
        background (`str`, *optional*, defaults to `"auto"`):
            `"auto"` uses a mask when there is one. `"none"` ignores every mask and uses the whole image.
        image_mean (`Sequence[float]`, *optional*, defaults to `(0.485, 0.456, 0.406)`):
            The per-channel mean subtracted from the image.
        image_std (`Sequence[float]`, *optional*, defaults to `(0.229, 0.224, 0.225)`):
            The per-channel standard deviation the image is divided by.
        crop_scale (`float`, *optional*, defaults to 1.1):
            The side of the crop relative to the larger side of the object's bounding box.
    """

    @register_to_config
    def __init__(self, size: int = 512, max_image_size: int = 1024, alpha_threshold: float = 0.8, background: str = "auto",
                 image_mean: Sequence[float] = (0.485, 0.456, 0.406), image_std: Sequence[float] = (0.229, 0.224, 0.225),
                 crop_scale: float = 1.1):
        super().__init__(size=size, max_image_size=max_image_size, alpha_threshold=alpha_threshold, background=background,
                         image_mean=image_mean, image_std=image_std, crop_scale=crop_scale)
