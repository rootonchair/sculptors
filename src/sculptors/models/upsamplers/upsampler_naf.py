"""NAF feature upsampler: image-guided upsampling of a vision model's patch features.

Port of ``NAF`` from https://github.com/valeoai/NAF (Apache-2.0); parameter names match its released
checkpoint. Each output pixel attends to the 9x9 patches around the one it falls in, with queries and keys
made from the image alone, so the same weights serve any feature extractor. The original runs that
attention through the compiled NATTEN extension; here it is gathers and a softmax, and it can be
evaluated at chosen pixels only, which is all Pixal3D needs.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...configuration_utils import register_to_config
from ..modeling_outputs import UpsamplerOutput
from ..modeling_utils import ModelMixin


class _EncBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, groups: int = 8):
        super().__init__()
        pad = dict(kernel_size=kernel_size, padding=kernel_size // 2, padding_mode="reflect")
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv1 = nn.Conv2d(channels, channels, **pad)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv2d(channels, channels, **pad)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # no skip connection, as released
        return self.conv2(F.silu(self.norm2(self.conv1(F.silu(self.norm1(x))))))


def _encoder(channels: int, kernel_size: int, layers: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(3, channels, kernel_size, padding=kernel_size // 2, padding_mode="reflect"),
                         *[_EncBlock(channels, kernel_size) for _ in range(layers)])


class _RoPE(nn.Module):
    """Axial rotary embedding of pixel positions in [-1, 1], pairing the two halves of each head's channels."""

    def __init__(self, dim: int, heads: int, base: float):
        super().__init__()
        self.heads, head_dim = heads, dim // heads
        self.register_buffer("periods", base ** (2 * torch.arange(head_dim // 4, dtype=torch.float32) / (head_dim // 2)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        ys = 2.0 * (torch.arange(0.5, h, device=x.device) / h) - 1.0
        xs = 2.0 * (torch.arange(0.5, w, device=x.device) / w) - 1.0
        coords = torch.stack(torch.meshgrid(ys, xs, indexing="ij"), -1).flatten(0, 1)  # (HW, 2)
        angles = (2 * math.pi * coords[:, :, None] / self.periods).flatten(1, 2).tile(2)  # (HW, head_dim)
        x = x.reshape(b, self.heads, c // self.heads, h * w).transpose(2, 3)  # (B, heads, HW, head_dim)
        x1, x2 = x.chunk(2, -1)
        x = x * angles.cos() + torch.cat([-x2, x1], -1) * angles.sin()
        return x.transpose(2, 3).reshape(b, c, h, w)


class _ImageEncoder(nn.Module):
    def __init__(self, dim: int, heads: int, rope_base: float, layers: int):
        super().__init__()
        self.encoder = _encoder(dim // 2, 1, layers)
        self.sem_encoder = _encoder(dim // 2, 3, layers)
        self.rope = _RoPE(dim, heads, rope_base)

    def forward(self, image: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
        if image.shape[-2] > 4 * size[0] or image.shape[-1] > 4 * size[1]:
            image = F.interpolate(image, size=(min(image.shape[-2], 4 * size[0], 4 * size[1]),
                                               min(image.shape[-1], 4 * size[1], 4 * size[0])),
                                  mode="bilinear", align_corners=False)
        x = torch.cat([self.encoder(image), self.sem_encoder(image)], 1)
        return self.rope(F.adaptive_avg_pool2d(x, size))


class NAFUpsampler(ModelMixin):
    """
    NAF, introduced in [NAF: Zero-Shot Feature Upsampling via Neighborhood Attention
    Filtering](https://huggingface.co/papers/2511.18452): image-guided upsampling of a vision model's patch
    features.

    Each output pixel attends to the `kernel_size x kernel_size` patches centred on the one it falls in. The
    queries and keys are computed from the image alone, so the same weights serve any feature extractor. The
    original runs that attention through the compiled NATTEN extension; here it is gathers and a softmax, and
    it can be evaluated at chosen pixels only.

    Parameters:
        dim (`int`, defaults to 256):
            The number of channels of the queries and keys.
        heads_attn (`int`, defaults to 4):
            The number of attention heads. The feature channels are split evenly between them.
        heads_rope (`int`, defaults to 4):
            The number of heads of the rotary position embedding.
        kernel_size (`int`, defaults to 9):
            The side of the neighbourhood of patches a pixel attends to.
        rope_base (`float`, defaults to 100.0):
            The base of the periods of the rotary position embedding.
        img_layers (`int`, defaults to 2):
            The number of blocks of each of the two image encoders.
    """

    @register_to_config
    def __init__(self, dim: int = 256, heads_attn: int = 4, heads_rope: int = 4, kernel_size: int = 9, rope_base: float = 100.0,
                 img_layers: int = 2):
        super().__init__()
        self.heads, self.kernel_size = heads_attn, kernel_size
        self.image_encoder = _ImageEncoder(dim, heads_rope, rope_base, img_layers)

    def queries_and_keys(self, image: torch.Tensor, feature_size: Tuple[int, int], size: Tuple[int, int]
                         ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute the attention queries and keys of one image. They depend on the image only, so they can be computed
        once and used with [`~NAFUpsampler.attend`] for several sets of pixels.

        Args:
            image (`torch.Tensor` of shape `(1, 3, H, W)`):
                The image, in `[0, 1]`.
            feature_size (`Tuple[int, int]`):
                The height and width of the feature map to upsample.
            size (`Tuple[int, int]`):
                The height and width of the upsampled map. Each must be a multiple of the feature map's.

        Returns:
            `tuple`: The queries of shape `(size[0], size[1], dim)` and the keys of shape
            `(feature_size[0], feature_size[1], dim)`.
        """
        if size[0] % feature_size[0] or size[1] % feature_size[1]:
            raise ValueError(f"output size {tuple(size)} is not a multiple of the feature size {tuple(feature_size)}")
        if min(feature_size) < self.kernel_size:
            raise ValueError(f"feature map {tuple(feature_size)} is smaller than the {self.kernel_size}-wide neighbourhood")
        q = self.image_encoder(image.to(self.dtype), tuple(size))
        return q[0].permute(1, 2, 0), F.adaptive_avg_pool2d(q, tuple(feature_size))[0].permute(1, 2, 0)

    def attend(self, queries: torch.Tensor, keys: torch.Tensor, features: torch.Tensor, pixels: torch.Tensor,
               size: Tuple[int, int], chunk: int = 4096) -> torch.Tensor:
        """
        Compute the upsampled features at chosen output pixels.

        A pixel attends to the `kernel_size^2` patches centred on its own. Near a border the window is shifted
        inside the map, not cut, which is what NATTEN does.

        Args:
            queries (`torch.Tensor`):
                The queries from [`~NAFUpsampler.queries_and_keys`].
            keys (`torch.Tensor`):
                The keys from [`~NAFUpsampler.queries_and_keys`].
            features (`torch.Tensor` of shape `(1, C, h, w)`):
                The feature map to upsample.
            pixels (`torch.Tensor` of shape `(num_pixels, 2)`):
                The output pixels as `(row, column)`.
            size (`Tuple[int, int]`):
                The height and width of the upsampled map.
            chunk (`int`, *optional*, defaults to 4096):
                The number of pixels evaluated at once.

        Returns:
            `torch.Tensor` of shape `(num_pixels, C)`: The upsampled features at `pixels`.
        """
        h, w, k, heads = keys.shape[0], keys.shape[1], self.kernel_size, self.heads
        values = features[0].permute(1, 2, 0)  # (h, w, C)
        steps = torch.arange(k, device=pixels.device)
        scale = (queries.shape[-1] // heads) ** -0.5
        out = []
        for start in range(0, pixels.shape[0], chunk):
            p = pixels[start:start + chunk].long()
            m = p.shape[0]
            rows = (torch.div(p[:, 0], size[0] // h, rounding_mode="floor") - k // 2).clamp(0, h - k)[:, None] + steps  # (M, k)
            cols = (torch.div(p[:, 1], size[1] // w, rounding_mode="floor") - k // 2).clamp(0, w - k)[:, None] + steps
            rows, cols = rows[:, :, None].expand(m, k, k), cols[:, None, :].expand(m, k, k)
            q = queries[p[:, 0], p[:, 1]].reshape(m, heads, 1, -1)
            key = keys[rows, cols].reshape(m, k * k, heads, -1).transpose(1, 2)  # (M, heads, k^2, d)
            attn = ((q * key).sum(-1) * scale).softmax(-1)  # (M, heads, k^2)
            v = values[rows, cols].reshape(m, k * k, heads, -1).transpose(1, 2)  # (M, heads, k^2, C / heads)
            out.append((attn[..., None].to(v.dtype) * v).sum(2).reshape(m, -1))
        return torch.cat(out)

    def upsample_at(self, image: torch.Tensor, features: torch.Tensor, size: Tuple[int, int], pixels: torch.Tensor,
                    chunk: int = 4096) -> torch.Tensor:
        """
        Upsample a feature map at chosen output pixels, without building the whole map: a 1024^2 map of 1024
        channels would take 4 GB.

        Args:
            image (`torch.Tensor` of shape `(1, 3, H, W)`):
                The image, in `[0, 1]`.
            features (`torch.Tensor` of shape `(1, C, h, w)`):
                The feature map to upsample.
            size (`Tuple[int, int]`):
                The height and width of the upsampled map.
            pixels (`torch.Tensor` of shape `(num_pixels, 2)`):
                The output pixels as `(row, column)`.
            chunk (`int`, *optional*, defaults to 4096):
                The number of pixels evaluated at once.

        Returns:
            `torch.Tensor` of shape `(num_pixels, C)`: The upsampled features at `pixels`.
        """

        queries, keys = self.queries_and_keys(image, features.shape[-2:], size)
        return self.attend(queries, keys, features, pixels, size, chunk)

    def forward(self, image: torch.Tensor, features: torch.Tensor, size: Tuple[int, int], chunk: Optional[int] = 4096,
                return_dict: bool = True) -> Union[UpsamplerOutput, Tuple[torch.Tensor]]:
        """
        Upsample a whole feature map.

        Args:
            image (`torch.Tensor` of shape `(1, 3, H, W)`):
                The image, in `[0, 1]`.
            features (`torch.Tensor` of shape `(1, C, h, w)`):
                The feature map to upsample.
            size (`Tuple[int, int]`):
                The height and width of the result. Each must be a multiple of the feature map's.
            chunk (`int`, *optional*, defaults to 4096):
                The number of pixels evaluated at once.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return a [`UpsamplerOutput`] instead of a plain tuple.

        Returns:
            [`UpsamplerOutput`] or `tuple`: The upsampled feature map, of shape `(1, C, size[0], size[1])`: as
            `sample`, or as the only element of a tuple.
        """

        ys, xs = torch.arange(size[0], device=features.device), torch.arange(size[1], device=features.device)
        pixels = torch.stack(torch.meshgrid(ys, xs, indexing="ij"), -1).reshape(-1, 2)
        out = self.upsample_at(image, features, size, pixels, chunk)
        sample = out.reshape(1, size[0], size[1], -1).permute(0, 3, 1, 2)
        return UpsamplerOutput(sample) if return_dict else (sample,)
