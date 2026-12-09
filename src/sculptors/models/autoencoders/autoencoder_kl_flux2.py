"""The encoder of the FLUX.2 VAE, as an image encoder.

Port of the encoding path of ``diffusers.AutoencoderKLFlux2`` (Apache-2.0): a convolutional KL encoder with a
self-attention mid block, the 1x1 ``quant_conv``, and the batch-norm statistics FLUX.2 normalises its patchified
latents with. Parameter names are diffusers', so the released ``vae`` folder loads once the decoder is dropped.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...configuration_utils import register_to_config
from ..modeling_outputs import EncoderOutput
from ..modeling_utils import ModelMixin


class _ResnetBlock2D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, groups: int, eps: float = 1e-6):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, in_channels, eps=eps)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(groups, out_channels, eps=eps)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.conv_shortcut = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        if self.conv_shortcut is not None:
            x = self.conv_shortcut(x)
        return x + h


class _Downsample2D(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (0, 1, 0, 1)))  # diffusers pads right and bottom by one


class _DownEncoderBlock2D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, num_layers: int, groups: int, downsample: bool):
        super().__init__()
        self.resnets = nn.ModuleList([_ResnetBlock2D(in_channels if i == 0 else out_channels, out_channels, groups)
                                      for i in range(num_layers)])
        self.downsamplers = nn.ModuleList([_Downsample2D(out_channels)]) if downsample else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for resnet in self.resnets:
            x = resnet(x)
        if self.downsamplers is not None:
            x = self.downsamplers[0](x)
        return x


class _Attention(nn.Module):
    """diffusers' single-head spatial self-attention (``Attention`` with a group norm and a residual)."""

    def __init__(self, channels: int, groups: int, eps: float = 1e-6):
        super().__init__()
        self.group_norm = nn.GroupNorm(groups, channels, eps=eps)
        self.to_q = nn.Linear(channels, channels)
        self.to_k = nn.Linear(channels, channels)
        self.to_v = nn.Linear(channels, channels)
        self.to_out = nn.ModuleList([nn.Linear(channels, channels)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        tokens = self.group_norm(x.view(b, c, h * w)).transpose(1, 2)
        q, k, v = (proj(tokens)[:, None] for proj in (self.to_q, self.to_k, self.to_v))
        out = F.scaled_dot_product_attention(q, k, v)[:, 0]
        out = self.to_out[0](out).transpose(1, 2).reshape(b, c, h, w)
        return out + x


class _MidBlock2D(nn.Module):
    def __init__(self, channels: int, groups: int, attention: bool):
        super().__init__()
        self.attentions = nn.ModuleList([_Attention(channels, groups) if attention else nn.Identity()])
        self.resnets = nn.ModuleList([_ResnetBlock2D(channels, channels, groups) for _ in range(2)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.resnets[0](x)
        return self.resnets[1](self.attentions[0](x))


class _Encoder(nn.Module):
    def __init__(self, in_channels: int, latent_channels: int, block_out_channels: Sequence[int], layers_per_block: int,
                 groups: int, mid_attention: bool):
        super().__init__()
        self.conv_in = nn.Conv2d(in_channels, block_out_channels[0], 3, padding=1)
        channels = [block_out_channels[0], *block_out_channels]
        self.down_blocks = nn.ModuleList([
            _DownEncoderBlock2D(channels[i], channels[i + 1], layers_per_block, groups, downsample=i < len(block_out_channels) - 1)
            for i in range(len(block_out_channels))])
        self.mid_block = _MidBlock2D(block_out_channels[-1], groups, mid_attention)
        self.conv_norm_out = nn.GroupNorm(groups, block_out_channels[-1], eps=1e-6)
        self.conv_out = nn.Conv2d(block_out_channels[-1], 2 * latent_channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_in(x)
        for block in self.down_blocks:
            x = block(x)
        x = self.mid_block(x)
        return self.conv_out(F.silu(self.conv_norm_out(x)))


class AutoencoderKLFlux2Encoder(ModelMixin):
    """
    The encoder of the FLUX.2 VAE: images to latents, and the patchified, normalised latents FLUX.2 models read.

    Args:
        in_channels (`int`, *optional*, defaults to 3):
            The channels of the images.
        latent_channels (`int`, *optional*, defaults to 32):
            The channels of the latents.
        block_out_channels (`Sequence[int]`, *optional*, defaults to `(128, 256, 512, 512)`):
            The channels of each resolution; every block but the last halves the resolution.
        layers_per_block (`int`, *optional*, defaults to 2):
            The residual blocks per resolution.
        norm_num_groups (`int`, *optional*, defaults to 32):
            The groups of the group norms.
        mid_block_add_attention (`bool`, *optional*, defaults to `True`):
            Whether the middle block has self-attention.
        patch_size (`Sequence[int]`, *optional*, defaults to `(2, 2)`):
            The patch the latents are folded by before normalisation.
        batch_norm_eps (`float`, *optional*, defaults to 1e-4):
            Added to the running variance before normalising.
        torso_dtype (`str`, *optional*):
            The dtype the released model runs in, applied by `from_pretrained(dtype="auto")`.
    """

    @register_to_config
    def __init__(self, in_channels: int = 3, latent_channels: int = 32, block_out_channels: Sequence[int] = (128, 256, 512, 512),
                 layers_per_block: int = 2, norm_num_groups: int = 32, mid_block_add_attention: bool = True,
                 patch_size: Sequence[int] = (2, 2), batch_norm_eps: float = 1e-4, torso_dtype: Optional[str] = None):
        super().__init__()
        self.encoder = _Encoder(in_channels, latent_channels, block_out_channels, layers_per_block, norm_num_groups,
                                mid_block_add_attention)
        self.quant_conv = nn.Conv2d(2 * latent_channels, 2 * latent_channels, 1)
        self.bn = nn.BatchNorm2d(patch_size[0] * patch_size[1] * latent_channels, eps=batch_norm_eps, affine=False)

    def encode(self, images: torch.Tensor, generator: Optional[torch.Generator] = None, sample: bool = True,
               return_dict: bool = True) -> Union[EncoderOutput, Tuple[torch.Tensor]]:
        """
        Encode images to latents.

        Args:
            images (`torch.Tensor` of shape `(batch_size, 3, height, width)`):
                Images in `[-1, 1]`, in the model's dtype.
            generator (`torch.Generator`, *optional*):
                The source of the posterior's noise, drawn on the generator's device (the model's without one) in
                the model's dtype, as diffusers does.
            sample (`bool`, *optional*, defaults to `True`):
                Draw from the posterior, as diffusers' `latent_dist.sample()`; `False` returns its mean.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return an [`EncoderOutput`] or a tuple.

        Returns:
            [`EncoderOutput`] or `tuple`: `latents` of shape `(batch_size, latent_channels, height / 8, width / 8)`.
        """
        moments = self.quant_conv(self.encoder(images))
        mean, logvar = moments.chunk(2, dim=1)
        latents = mean
        if sample:
            std = torch.exp(0.5 * logvar.clamp(-30.0, 20.0))
            device = generator.device if generator is not None else mean.device
            noise = torch.randn(mean.shape, generator=generator, device=device, dtype=mean.dtype).to(mean.device)
            latents = mean + std * noise
        return EncoderOutput(latents=latents) if return_dict else (latents,)

    def normalize(self, latents: torch.Tensor) -> torch.Tensor:
        """
        Fold 2x2 patches of the latents into channels and normalise them with the batch-norm statistics, in the
        latents' dtype.

        Args:
            latents (`torch.Tensor` of shape `(batch_size, latent_channels, h, w)`):
                The latents [`~AutoencoderKLFlux2Encoder.encode`] returned.

        Returns:
            `torch.Tensor` of shape `(batch_size, 4 * latent_channels, h / 2, w / 2)`.
        """
        b, c, h, w = latents.shape
        ph, pw = self.config["patch_size"]
        latents = latents.view(b, c, h // ph, ph, w // pw, pw).permute(0, 1, 3, 5, 2, 4).reshape(b, c * ph * pw, h // ph, w // pw)
        mean = self.bn.running_mean.view(1, -1, 1, 1).to(latents.device, latents.dtype)
        std = torch.sqrt(self.bn.running_var.view(1, -1, 1, 1) + self.config["batch_norm_eps"]).to(latents.device, latents.dtype)
        return (latents - mean) / std

    def forward(self, images: torch.Tensor, generator: Optional[torch.Generator] = None,
                return_dict: bool = True) -> Union[EncoderOutput, Tuple[torch.Tensor]]:
        """The normalised, patchified latents of `images` (see [`~AutoencoderKLFlux2Encoder.encode`]), as `latents`
        of an [`EncoderOutput`] or the only element of a tuple."""
        latents = self.normalize(self.encode(images, generator, return_dict=False)[0])
        return EncoderOutput(latents=latents) if return_dict else (latents,)
