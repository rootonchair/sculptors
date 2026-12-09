"""BiRefNet: foreground segmentation at high resolution, used as a ``background_remover``.

Port of the inference path of https://github.com/ZhengPeng7/BiRefNet (MIT) in its
released configuration: a Swin backbone run on the image and on a half-size copy,
and a decoder that re-reads image patches at every scale and mixes context with
deformable convolutions. Parameter names match the original checkpoint, so
``BiRefNet.from_pretrained("ZhengPeng7/BiRefNet")`` loads the original weight
file as it is, without running the repo's remote code.

The deformable convolution is written here with ``grid_sample`` (the original
calls ``torchvision.ops.deform_conv2d``), so it needs no torchvision and runs
on every device.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .matting_utils import BackgroundRemoverMixin
from ...configuration_utils import register_to_config
from ..modeling_outputs import SegmentationOutput
from ..modeling_utils import ModelMixin


# -- Swin backbone ---------------------------------------------------------------
def _windows(x: torch.Tensor, size: int) -> torch.Tensor:
    """(B, H, W, C) -> (B * windows, size * size, C)."""
    b, h, w, c = x.shape
    x = x.view(b, h // size, size, w // size, size, c)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(-1, size * size, c)


def _unwindows(x: torch.Tensor, size: int, h: int, w: int) -> torch.Tensor:
    """Inverse of ``_windows`` -> (B, H, W, C)."""
    b = x.shape[0] // ((h // size) * (w // size))
    x = x.view(b, h // size, w // size, size, size, -1)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(b, h, w, -1)


class _WindowAttention(nn.Module):
    def __init__(self, dim: int, window_size: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.relative_position_bias_table = nn.Parameter(torch.zeros((2 * window_size - 1) ** 2, num_heads))
        coords = torch.stack(torch.meshgrid(torch.arange(window_size), torch.arange(window_size), indexing="ij")).flatten(1)
        rel = (coords[:, :, None] - coords[:, None, :]).permute(1, 2, 0) + (window_size - 1)
        self.register_buffer("relative_position_index", rel[..., 0] * (2 * window_size - 1) + rel[..., 1])
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        attn = (q * (c // self.num_heads) ** -0.5) @ k.transpose(-2, -1)
        attn = attn + self.relative_position_bias_table[self.relative_position_index.view(-1)].view(n, n, -1).permute(2, 0, 1)
        if mask is not None:  # (windows, n, n), the same for every image of the batch
            attn = (attn.view(-1, mask.shape[0], self.num_heads, n, n) + mask[None, :, None]).view(-1, self.num_heads, n, n)
        return self.proj((attn.softmax(-1) @ v).transpose(1, 2).reshape(b, n, c))


class _Mlp(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * 4)
        self.fc2 = nn.Linear(dim * 4, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class _SwinBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, window_size: int, shift: int):
        super().__init__()
        self.window_size, self.shift = window_size, shift
        self.norm1 = nn.LayerNorm(dim)
        self.attn = _WindowAttention(dim, window_size, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = _Mlp(dim)

    def forward(self, x: torch.Tensor, h: int, w: int, mask: torch.Tensor) -> torch.Tensor:
        b, _, c = x.shape
        ws = self.window_size
        y = self.norm1(x).view(b, h, w, c)
        y = F.pad(y, (0, 0, 0, (ws - w % ws) % ws, 0, (ws - h % ws) % ws))
        hp, wp = y.shape[1:3]
        if self.shift:
            y = torch.roll(y, (-self.shift, -self.shift), (1, 2))
        y = _unwindows(self.attn(_windows(y, ws), mask if self.shift else None), ws, hp, wp)
        if self.shift:
            y = torch.roll(y, (self.shift, self.shift), (1, 2))
        x = x + y[:, :h, :w].reshape(b, h * w, c)
        return x + self.mlp(self.norm2(x))


class _PatchMerging(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = nn.LayerNorm(4 * dim)

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        b, _, c = x.shape
        x = F.pad(x.view(b, h, w, c), (0, 0, 0, w % 2, 0, h % 2))
        x = torch.cat([x[:, 0::2, 0::2], x[:, 1::2, 0::2], x[:, 0::2, 1::2], x[:, 1::2, 1::2]], -1)
        return self.reduction(self.norm(x.view(b, -1, 4 * c)))


class _SwinStage(nn.Module):
    def __init__(self, dim: int, depth: int, num_heads: int, window_size: int, downsample: bool):
        super().__init__()
        self.window_size = window_size
        self.blocks = nn.ModuleList(_SwinBlock(dim, num_heads, window_size, (i % 2) * (window_size // 2)) for i in range(depth))
        self.downsample = _PatchMerging(dim) if downsample else None

    def _shift_mask(self, h: int, w: int, like: torch.Tensor) -> torch.Tensor:
        """Additive mask keeping tokens that were not neighbours before the cyclic shift apart."""
        ws, shift = self.window_size, self.window_size // 2
        hp, wp = -(-h // ws) * ws, -(-w // ws) * ws
        region = torch.zeros(1, hp, wp, 1, device=like.device)
        spans = (slice(0, -ws), slice(-ws, -shift), slice(-shift, None))
        for i, hs in enumerate(spans):
            for j, wsl in enumerate(spans):
                region[:, hs, wsl] = i * 3 + j
        region = _windows(region, ws)[..., 0]
        return ((region[:, None] - region[:, :, None]) != 0).to(like.dtype) * -100.0

    def forward(self, x: torch.Tensor, h: int, w: int):
        mask = self._shift_mask(h, w, x)
        for block in self.blocks:
            x = block(x, h, w, mask)
        if self.downsample is None:
            return x, x, h, w
        return x, self.downsample(x, h, w), (h + 1) // 2, (w + 1) // 2


class _PatchEmbed(nn.Module):
    def __init__(self, patch_size: int, dim: int):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(3, dim, patch_size, patch_size)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor):
        p = self.patch_size
        x = self.proj(F.pad(x, (0, -x.shape[-1] % p, 0, -x.shape[-2] % p)))
        return self.norm(x.flatten(2).transpose(1, 2)), x.shape[2], x.shape[3]


class _Swin(nn.Module):
    """Swin Transformer returning the four stage outputs as (B, C, H, W) maps."""

    def __init__(self, embed_dim: int, depths: Sequence[int], num_heads: Sequence[int], window_size: int):
        super().__init__()
        self.patch_embed = _PatchEmbed(4, embed_dim)
        self.layers = nn.ModuleList(
            _SwinStage(embed_dim * 2 ** i, depth, num_heads[i], window_size, downsample=i < len(depths) - 1)
            for i, depth in enumerate(depths))
        for i in range(len(depths)):
            setattr(self, f"norm{i}", nn.LayerNorm(embed_dim * 2 ** i))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        x, h, w = self.patch_embed(x)
        outs = []
        for i, layer in enumerate(self.layers):
            out, x, next_h, next_w = layer(x, h, w)
            outs.append(getattr(self, f"norm{i}")(out).view(-1, h, w, out.shape[-1]).permute(0, 3, 1, 2))
            h, w = next_h, next_w
        return tuple(outs)


# -- Decoder ---------------------------------------------------------------------
class _DeformableConv2d(nn.Module):
    """Modulated deformable convolution (stride 1): every kernel tap samples at a learned offset.

    Same result as ``torchvision.ops.deform_conv2d``: offsets are (dy, dx) per tap in row-major
    order, sampling is bilinear with zeros outside the map.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int):
        super().__init__()
        self.kernel_size, self.padding = kernel_size, kernel_size // 2
        self.offset_conv = nn.Conv2d(in_channels, 2 * kernel_size ** 2, kernel_size, padding=self.padding)
        self.modulator_conv = nn.Conv2d(in_channels, kernel_size ** 2, kernel_size, padding=self.padding)
        self.regular_conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=self.padding, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        offset = self.offset_conv(x)
        modulator = 2.0 * torch.sigmoid(self.modulator_conv(x))
        b, _, h, w = x.shape
        # Sampling positions in float32 even when the network runs in half precision: a half-precision coordinate
        # on a 1024-pixel map is off by up to a quarter of a pixel after normalisation, several times the rounding
        # of torchvision's kernel.
        coords = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
        source, offset = x.to(coords), offset.to(coords)
        ys = torch.arange(h, device=x.device, dtype=coords).view(1, h, 1)
        xs = torch.arange(w, device=x.device, dtype=coords).view(1, 1, w)
        weight = self.regular_conv.weight
        out = 0
        for tap in range(self.kernel_size ** 2):
            i, j = divmod(tap, self.kernel_size)
            py = ys + (i - self.padding) + offset[:, 2 * tap]
            px = xs + (j - self.padding) + offset[:, 2 * tap + 1]
            grid = torch.stack([2 * px / max(w - 1, 1) - 1, 2 * py / max(h - 1, 1) - 1], -1)
            sampled = F.grid_sample(source, grid, mode="bilinear", padding_mode="zeros", align_corners=True).to(x.dtype)
            out = out + F.conv2d(sampled * modulator[:, tap:tap + 1], weight[:, :, i:i + 1, j:j + 1])
        return out


class _ASPPBranch(nn.Module):
    def __init__(self, in_channels: int, planes: int, kernel_size: int):
        super().__init__()
        self.atrous_conv = _DeformableConv2d(in_channels, planes, kernel_size)
        self.bn = nn.BatchNorm2d(planes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.bn(self.atrous_conv(x)))


class _ASPPDeformable(nn.Module):
    """Parallel deformable convolutions of several sizes plus a global-pool branch."""

    def __init__(self, channels: int, planes: int = 256, kernel_sizes: Sequence[int] = (1, 3, 7)):
        super().__init__()
        self.aspp1 = _ASPPBranch(channels, planes, 1)
        self.aspp_deforms = nn.ModuleList(_ASPPBranch(channels, planes, k) for k in kernel_sizes)
        self.global_avg_pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, planes, 1, bias=False),
                                             nn.BatchNorm2d(planes), nn.ReLU())
        self.conv1 = nn.Conv2d(planes * (2 + len(kernel_sizes)), channels, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = self.global_avg_pool(x).expand(-1, -1, *x.shape[2:])
        x = torch.cat([self.aspp1(x), *[branch(x) for branch in self.aspp_deforms], pooled], 1)
        return F.relu(self.bn1(self.conv1(x)))


class _DecoderBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, inter_channels: int = 64):
        super().__init__()
        self.conv_in = nn.Conv2d(in_channels, inter_channels, 3, padding=1)
        self.bn_in = nn.BatchNorm2d(inter_channels)
        self.dec_att = _ASPPDeformable(inter_channels)
        self.conv_out = nn.Conv2d(inter_channels, out_channels, 3, padding=1)
        self.bn_out = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn_out(self.conv_out(self.dec_att(F.relu(self.bn_in(self.conv_in(x))))))


class _LateralBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class _SimpleConvs(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, inter_channels: int = 64):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, inter_channels, 3, padding=1)
        self.conv_out = nn.Conv2d(inter_channels, out_channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_out(self.conv1(x))


def _resize(x: torch.Tensor, size) -> torch.Tensor:
    return F.interpolate(x, size=tuple(size), mode="bilinear", align_corners=True)


def _image_patches(image: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Fold the image down to the map size of ``like`` by stacking its patches as channels (pixel-unshuffle, patch index last)."""
    b, c, height, width = image.shape
    gh, gw = height // like.shape[-2], width // like.shape[-1]
    x = image.view(b, c, gh, height // gh, gw, width // gw).permute(0, 1, 2, 4, 3, 5)
    return x.reshape(b, c * gh * gw, height // gh, width // gw)


class _Decoder(nn.Module):
    def __init__(self, channels: List[int]):
        super().__init__()
        c = channels  # deepest first
        folds = [32, 16, 8, 4, 1]  # image size over map size at each scale
        widths = [c[0] // 8, c[0] // 8, c[1] // 8, c[2] // 8, c[3] // 8]
        for name, fold, width in zip(("ipt_blk5", "ipt_blk4", "ipt_blk3", "ipt_blk2", "ipt_blk1"), folds, widths):
            setattr(self, name, _SimpleConvs(3 * fold ** 2, width))
        self.decoder_block4 = _DecoderBlock(c[0] + widths[0], c[1])
        self.decoder_block3 = _DecoderBlock(c[1] + widths[1], c[2])
        self.decoder_block2 = _DecoderBlock(c[2] + widths[2], c[3])
        self.decoder_block1 = _DecoderBlock(c[3] + widths[3], c[3] // 2)
        self.conv_out1 = nn.Sequential(nn.Conv2d(c[3] // 2 + widths[4], 1, 1))
        for i, width in ((4, c[1]), (3, c[2]), (2, c[3])):
            setattr(self, f"lateral_block{i}", _LateralBlock(width))
            # Gradient-attention gate on each scale's features.
            setattr(self, f"gdt_convs_{i}", nn.Sequential(nn.Conv2d(width, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU()))
            setattr(self, f"gdt_convs_attn_{i}", nn.Sequential(nn.Conv2d(16, 1, 1)))
            # Training-only heads. They are in the checkpoint, so they stay here to load it unchanged.
            setattr(self, f"gdt_convs_pred_{i}", nn.Sequential(nn.Conv2d(16, 1, 1)))
            setattr(self, f"conv_ms_spvn_{i}", nn.Conv2d(width, 1, 1))

    def _stage(self, i: int, x: torch.Tensor) -> torch.Tensor:
        x = getattr(self, f"decoder_block{i}")(x)
        return x * getattr(self, f"gdt_convs_attn_{i}")(getattr(self, f"gdt_convs_{i}")(x)).sigmoid()

    def _with_image(self, name: str, x: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
        return torch.cat([x, getattr(self, name)(_resize(_image_patches(image, x), x.shape[2:]))], 1)

    def forward(self, image: torch.Tensor, x1: torch.Tensor, x2: torch.Tensor, x3: torch.Tensor, x4: torch.Tensor) -> torch.Tensor:
        p = self._stage(4, self._with_image("ipt_blk5", x4, image))
        p = _resize(p, x3.shape[2:]) + self.lateral_block4(x3)
        p = self._stage(3, self._with_image("ipt_blk4", p, image))
        p = _resize(p, x2.shape[2:]) + self.lateral_block3(x2)
        p = self._stage(2, self._with_image("ipt_blk3", p, image))
        p = _resize(p, x1.shape[2:]) + self.lateral_block2(x1)
        p = self.decoder_block1(self._with_image("ipt_blk2", p, image))
        p = _resize(p, image.shape[2:])
        return self.conv_out1(self._with_image("ipt_blk1", p, image))


class BiRefNet(BackgroundRemoverMixin, ModelMixin):
    """
    BiRefNet, introduced in [Bilateral Reference for High-Resolution Dichotomous Image
    Segmentation](https://huggingface.co/papers/2401.03407): foreground segmentation at high resolution.

    A Swin backbone runs on the image and on a half-size copy, and a decoder re-reads image patches at every
    scale and mixes context with deformable convolutions. In sculptors the model is used as the
    `background_remover` component of the image-to-3D pipelines, through
    [`~BackgroundRemoverMixin.predict_masks`].

    The defaults are the released general model: Swin-L, trained at 1024 pixels.

    Parameters:
        input_size (`int`, defaults to 1024):
            The side [`~BackgroundRemoverMixin.predict_masks`] resizes images to.
        embed_dim (`int`, defaults to 192):
            The number of channels of the backbone's first stage.
        depths (`Sequence[int]`, defaults to `(2, 2, 18, 2)`):
            The number of blocks of each backbone stage.
        num_heads (`Sequence[int]`, defaults to `(6, 12, 24, 48)`):
            The number of attention heads of each backbone stage.
        window_size (`int`, defaults to 12):
            The side of the backbone's attention windows.
        image_mean (`Sequence[float]`, defaults to `(0.485, 0.456, 0.406)`):
            The mean [`~BackgroundRemoverMixin.predict_masks`] normalises images with.
        image_std (`Sequence[float]`, defaults to `(0.229, 0.224, 0.225)`):
            The standard deviation [`~BackgroundRemoverMixin.predict_masks`] normalises images with.
    """

    @register_to_config
    def __init__(self, input_size: int = 1024, embed_dim: int = 192, depths: Sequence[int] = (2, 2, 18, 2),
                 num_heads: Sequence[int] = (6, 12, 24, 48), window_size: int = 12,
                 image_mean: Sequence[float] = (0.485, 0.456, 0.406), image_std: Sequence[float] = (0.229, 0.224, 0.225)):
        super().__init__()
        if input_size % 32:
            raise ValueError("input_size must be a multiple of 32")
        self.input_size, self.image_mean, self.image_std = input_size, list(image_mean), list(image_std)
        self.bb = _Swin(embed_dim, depths, num_heads, window_size)
        # Each scale holds the features of the image and of its half-size copy, side by side.
        channels = [embed_dim * 2 ** i * 2 for i in (3, 2, 1, 0)]
        self.squeeze_module = nn.Sequential(_DecoderBlock(sum(channels), channels[0]))
        self.decoder = _Decoder(channels)

    def forward(self, pixel_values: torch.Tensor, return_dict: bool = True) -> Union[SegmentationOutput, Tuple[torch.Tensor]]:
        """
        Args:
            pixel_values (`torch.Tensor` of shape `(batch_size, 3, H, W)`):
                The normalised images. `H` and `W` must be multiples of 32.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return a [`SegmentationOutput`] instead of a plain tuple.

        Returns:
            [`SegmentationOutput`] or `tuple`: The foreground logits, of shape `(batch_size, 1, H, W)`: as `logits`,
            or as the only element of a tuple. Apply a sigmoid for a mask.
        """
        x = pixel_values.to(self.bb.patch_embed.proj.weight.dtype)
        if x.shape[-2] % 32 or x.shape[-1] % 32:
            raise ValueError(f"height and width must be multiples of 32, got {tuple(x.shape[-2:])}")
        full = self.bb(x)
        half = self.bb(_resize(x, (x.shape[-2] // 2, x.shape[-1] // 2)))
        x1, x2, x3, x4 = (torch.cat([f, _resize(h, f.shape[2:])], 1) for f, h in zip(full, half))
        # The deepest map also sees the three shallower ones.
        x4 = self.squeeze_module(torch.cat([_resize(x1, x4.shape[2:]), _resize(x2, x4.shape[2:]), _resize(x3, x4.shape[2:]), x4], 1))
        logits = self.decoder(x, x1, x2, x3, x4)
        return SegmentationOutput(logits) if return_dict else (logits,)
