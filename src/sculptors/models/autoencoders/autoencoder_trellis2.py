"""TRELLIS.2 decoders.

``Trellis2StructureDecoder``: dense 3D convolutions, structure latent 16^3 -> occupancy 64^3. Port of
``SparseStructureDecoder``; TRELLIS.2 reuses the checkpoint released with TRELLIS (``microsoft/TRELLIS-image-large``).

``Trellis2SparseDecoder``: sparse convolutions on the occupied voxels, latent grid -> a 16 times finer
grid, used for the shape (7 channels of a flexible dual grid) and for the texture (6 PBR channels).
Port of ``SparseUnetVaeDecoder`` / ``FlexiDualGridVaeDecoder``. Each upsampling step splits a voxel
into the children the shape decoder predicts as occupied; the texture decoder follows those splits.

From https://github.com/microsoft/TRELLIS.2 (MIT). Parameter names and layouts match the original checkpoints.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...sparse import ops as sparse_ops
from ...sparse.tensor import SparseTensor
from ...configuration_utils import register_to_config
from ..modeling_outputs import DecoderOutput, SparseDecoderOutput
from ..modeling_utils import ModelMixin


class _ChannelLayerNorm(nn.LayerNorm):
    """Layer norm over the channel axis of (B, C, D, H, W), computed in float32."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.layer_norm(x.float().movedim(1, -1), self.normalized_shape, self.weight.float(), self.bias.float(), self.eps)
        return y.movedim(-1, 1).to(x.dtype)


class _ResBlock3d(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.norm1, self.norm2 = _ChannelLayerNorm(channels), _ChannelLayerNorm(channels)
        self.conv1 = nn.Conv3d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        return x + self.conv2(F.silu(self.norm2(h)))


class _Upsample3d(nn.Module):
    """Convolution to 8x the channels, then a 3D pixel shuffle to twice the resolution."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels * 8, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        b, c, d, h, w = x.shape
        x = x.reshape(b, c // 8, 2, 2, 2, d, h, w).permute(0, 1, 5, 2, 6, 3, 7, 4)
        return x.reshape(b, c // 8, d * 2, h * 2, w * 2)


class Trellis2StructureDecoder(ModelMixin):
    """
    The structure decoder of TRELLIS.2: dense 3D convolutions that turn the structure latent into occupancy on
    a grid four times finer.

    TRELLIS.2 reuses the checkpoint released with TRELLIS, introduced in [Structured 3D Latents for Scalable and
    Versatile 3D Generation](https://huggingface.co/papers/2412.01506).

    Parameters:
        out_channels (`int`, defaults to 1):
            The number of output channels: one occupancy logit.
        latent_channels (`int`, defaults to 8):
            The number of channels of the structure latent.
        num_res_blocks (`int`, defaults to 2):
            The number of residual blocks at each level.
        channels (`Sequence[int]`, defaults to `(512, 128, 32)`):
            The number of channels at each level. The grid doubles between levels.
        num_res_blocks_middle (`int`, defaults to 2):
            The number of residual blocks before the first level.
        torso_dtype (`str`, *optional*):
            The precision the weights were released for, `"float16"`. Casting to it with [`~ModelMixin.cast`]
            leaves the first and last layers in float32.
    """

    _torso = ("middle_block", "blocks")

    @register_to_config
    def __init__(self, out_channels: int = 1, latent_channels: int = 8, num_res_blocks: int = 2,
                 channels: Sequence[int] = (512, 128, 32), num_res_blocks_middle: int = 2, torso_dtype: Optional[str] = None):
        super().__init__()
        self.latent_channels = latent_channels
        self.input_layer = nn.Conv3d(latent_channels, channels[0], 3, padding=1)
        self.middle_block = nn.Sequential(*[_ResBlock3d(channels[0]) for _ in range(num_res_blocks_middle)])
        blocks = []
        for i, ch in enumerate(channels):
            blocks += [_ResBlock3d(ch) for _ in range(num_res_blocks)]
            if i < len(channels) - 1:
                blocks.append(_Upsample3d(ch, channels[i + 1]))
        self.blocks = nn.ModuleList(blocks)
        self.out_layer = nn.Sequential(_ChannelLayerNorm(channels[-1]), nn.SiLU(), nn.Conv3d(channels[-1], out_channels, 3, padding=1))

    def forward(self, latents: torch.Tensor, return_dict: bool = True) -> Union[DecoderOutput, Tuple[torch.Tensor]]:
        """
        Args:
            latents (`torch.Tensor` of shape `(batch_size, latent_channels, R, R, R)`):
                The structure latent.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return a [`DecoderOutput`] instead of a plain tuple.

        Returns:
            [`DecoderOutput`] or `tuple`: The occupancy logits in float32, of shape `(batch_size, 1, 4R, 4R, 4R)`:
            as `sample`, or as the only element of a tuple. A positive value means the voxel is occupied.
        """
        dtype = self.input_layer.weight.dtype
        h = self.middle_block(self.input_layer(latents.to(dtype)).to(self.torso_dtype))
        for block in self.blocks:
            h = block(h)
        sample = self.out_layer(h.to(dtype))
        return DecoderOutput(sample) if return_dict else (sample,)


# -- sparse decoder -------------------------------------------------------------
def _norm32(x: torch.Tensor, norm: Optional[nn.LayerNorm] = None) -> torch.Tensor:
    """Layer norm (eps 1e-6) over channels in float32; without ``norm`` it has no learned scale."""
    if norm is None:
        return F.layer_norm(x.float(), x.shape[-1:], eps=1e-6).to(x.dtype)
    return F.layer_norm(x.float(), x.shape[-1:], norm.weight.float(), norm.bias.float(), norm.eps).to(x.dtype)


_ROW_CHUNK = 1 << 19


class _SubmConv3d(nn.Module):
    """3^3 submanifold convolution with the weight laid out as in the original checkpoint: (out, kx, ky, kz, in)."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_channels, 3, 3, 3, in_channels))
        self.bias = nn.Parameter(torch.zeros(out_channels))
        nn.init.normal_(self.weight, std=(27 * in_channels) ** -0.5)

    def forward(self, x: SparseTensor) -> SparseTensor:
        weight = self.weight.reshape(self.weight.shape[0], 27, -1).permute(1, 2, 0)
        return sparse_ops.sparse_conv3d(x, weight, self.bias, 3)


class _ConvNeXtBlock(nn.Module):
    def __init__(self, channels: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=1e-6)
        self.conv = _SubmConv3d(channels, channels)
        self.mlp = nn.Sequential(nn.Linear(channels, int(channels * mlp_ratio)), nn.SiLU(), nn.Linear(int(channels * mlp_ratio), channels))

    def forward(self, x: SparseTensor) -> SparseTensor:
        h = self.conv(x).feats
        # The MLP is four times wider than the features and the norm runs in float32: on the millions of voxels of
        # the last levels that is most of the decoder's memory. Rows are independent, so they go through in pieces.
        out = torch.empty_like(x.feats)
        for start in range(0, h.shape[0], _ROW_CHUNK):
            rows = slice(start, start + _ROW_CHUNK)
            out[rows] = x.feats[rows] + self.mlp(_norm32(h[rows], self.norm))
        return x.replace(out)


def channel_to_space(x: SparseTensor, children: torch.Tensor) -> SparseTensor:
    """Split every voxel into its children marked in ``children`` (N, 8) bool, at twice the resolution.

    A voxel's features are 8 groups of channels, one per child; child ``k`` sits at offset
    ``(k % 2, k // 2 % 2, k // 4)`` and takes group ``k``. Voxels with no child disappear.
    """
    parent, child = children.nonzero().unbind(1)
    coords = x.coords[parent].clone()
    coords[:, 1:] = coords[:, 1:] * 2 + torch.stack([child % 2, child // 2 % 2, child // 4], 1).to(coords.dtype)
    feats = x.feats.reshape(x.feats.shape[0], 8, -1)[parent, child]
    return SparseTensor(coords, feats, x.resolution * 2, x.batch_size)


class _UpsampleBlock(nn.Module):
    """Residual block that doubles the resolution by channel-to-space, with or without its own child prediction."""

    def __init__(self, channels: int, out_channels: int, pred_subdiv: bool):
        super().__init__()
        self.repeat = out_channels // (channels // 8)
        self.norm1 = nn.LayerNorm(channels, eps=1e-6)
        self.conv1 = _SubmConv3d(channels, out_channels * 8)
        self.conv2 = _SubmConv3d(out_channels, out_channels)
        if pred_subdiv:
            self.to_subdiv = nn.Linear(channels, 8)

    def forward(self, x: SparseTensor, subdiv: Optional[torch.Tensor] = None) -> Tuple[SparseTensor, torch.Tensor]:
        """``subdiv``: child logits (N, 8) to follow; predicted here when the block has ``to_subdiv``. Returns them too."""
        if hasattr(self, "to_subdiv"):
            subdiv = self.to_subdiv(x.feats)
        children = subdiv > 0
        h = self.conv1(x.replace(F.silu(_norm32(x.feats, self.norm1))))
        h, skip = channel_to_space(h, children), channel_to_space(x, children)
        h = self.conv2(h.replace(F.silu(_norm32(h.feats))))
        return h.replace(h.feats + skip.feats.repeat_interleave(self.repeat, dim=1)), subdiv


class Trellis2SparseDecoder(ModelMixin):
    """
    The sparse decoder of TRELLIS.2, introduced in [Native and Compact Structured Latents for 3D
    Generation](https://huggingface.co/papers/2512.14692). The same class decodes the shape latent and the
    texture latent.

    Sparse convolutions on the occupied voxels turn a latent grid into a grid 16 times finer. Each upsampling
    step splits a voxel into eight children and keeps the ones that exist.

    Parameters:
        out_channels (`int`, defaults to 7):
            The number of output channels: 7 for the shape (a vertex offset, three edge flags and a
            quad-splitting weight per voxel, which make a flexible dual grid), 6 for the texture (base colour,
            metallic, roughness, alpha).
        model_channels (`Sequence[int]`, defaults to `(1024, 512, 256, 128, 64)`):
            The number of channels at each level, coarse to fine.
        latent_channels (`int`, defaults to 32):
            The number of channels of the latent.
        num_blocks (`Sequence[int]`, defaults to `(4, 16, 8, 4, 0)`):
            The number of ConvNeXt blocks at each level. An upsampling block sits between levels.
        pred_subdiv (`bool`, defaults to `True`):
            Whether each upsampling step predicts which children of a voxel exist. `True` for the shape decoder.
            The texture decoder uses `False` and follows the shape decoder's predictions, passed as
            `guide_subs`.
        latent_mean (`Sequence[float]`, *optional*):
            The per-channel mean of the latent. The flow models work on `(latent - mean) / std`.
        latent_std (`Sequence[float]`, *optional*):
            The per-channel standard deviation of the latent.
        torso_dtype (`str`, *optional*):
            The precision the weights were released for, `"float16"`. Casting to it with [`~ModelMixin.cast`]
            leaves the first and last layers in float32.
    """

    _torso = ("blocks",)
    _torso_layers = (nn.Linear, _SubmConv3d)

    @register_to_config
    def __init__(self, out_channels: int = 7, model_channels: Sequence[int] = (1024, 512, 256, 128, 64), latent_channels: int = 32,
                 num_blocks: Sequence[int] = (4, 16, 8, 4, 0), pred_subdiv: bool = True,
                 latent_mean: Optional[Sequence[float]] = None, latent_std: Optional[Sequence[float]] = None,
                 torso_dtype: Optional[str] = None):
        super().__init__()
        self.out_channels, self.latent_channels, self.pred_subdiv = out_channels, latent_channels, pred_subdiv
        self.register_buffer("latent_mean", torch.tensor(latent_mean or [0.0] * latent_channels), persistent=False)
        self.register_buffer("latent_std", torch.tensor(latent_std or [1.0] * latent_channels), persistent=False)
        self.from_latent = nn.Linear(latent_channels, model_channels[0])
        self.output_layer = nn.Linear(model_channels[-1], out_channels)
        self.blocks = nn.ModuleList()
        for i, count in enumerate(num_blocks):
            level = [_ConvNeXtBlock(model_channels[i]) for _ in range(count)]
            if i < len(num_blocks) - 1:
                level.append(_UpsampleBlock(model_channels[i], model_channels[i + 1], pred_subdiv))
            self.blocks.append(nn.ModuleList(level))

    def normalize(self, latents: torch.Tensor) -> torch.Tensor:
        """
        Convert latents as this decoder takes them into the normalised latents the flow models work on.

        Args:
            latents (`torch.Tensor` of shape `(num_voxels, latent_channels)`):
                The decoder's latents.

        Returns:
            `torch.Tensor`: `(latents - latent_mean) / latent_std`, in float32.
        """
        return (latents.float() - self.latent_mean.float().to(latents.device)) / self.latent_std.float().to(latents.device)

    def denormalize(self, latents: torch.Tensor) -> torch.Tensor:
        """
        Convert normalised latents from a flow model into the latents this decoder takes.

        Args:
            latents (`torch.Tensor` of shape `(num_voxels, latent_channels)`):
                The normalised latents.

        Returns:
            `torch.Tensor`: `latents * latent_std + latent_mean`, in float32.
        """
        return latents.float() * self.latent_std.float().to(latents.device) + self.latent_mean.float().to(latents.device)

    def _run(self, x: SparseTensor, guide_subs: Optional[List[torch.Tensor]], levels: int) -> Tuple[SparseTensor, List[torch.Tensor]]:
        if not self.pred_subdiv and guide_subs is None:
            raise ValueError("this decoder does not predict subdivisions: pass guide_subs from the shape decoder")
        h = x.replace(self.from_latent(x.feats.to(self.from_latent.weight.dtype)).to(self.torso_dtype))
        subs: List[torch.Tensor] = []
        for i, level in enumerate(self.blocks[:levels]):
            for block in level:
                if isinstance(block, _UpsampleBlock):
                    h, sub = block(h, None if self.pred_subdiv else guide_subs[i].to(h.device))
                    subs.append(sub)
                else:
                    h = block(h)
        return h, subs

    def forward(self, x: SparseTensor, guide_subs: Optional[List[torch.Tensor]] = None, return_dict: bool = True
                ) -> Union[SparseDecoderOutput, Tuple[SparseTensor, List[torch.Tensor]]]:
        """
        Args:
            x ([`SparseTensor`]):
                The latent on the occupied voxels, with `latent_channels` features.
            guide_subs (`List[torch.Tensor]`, *optional*):
                The child logits of another decoder's upsampling steps, to follow in place of predicting them.
                Required when `pred_subdiv` is `False`.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return a [`SparseDecoderOutput`] instead of a plain tuple.

        Returns:
            [`SparseDecoderOutput`] or `tuple`: The decoded [`SparseTensor`] with `out_channels` features on the
            fine voxels as `sample`, and the child logits of every upsampling step, coarse to fine, as
            `subdivisions`; or the two as a tuple.
        """
        h, subs = self._run(x, guide_subs, len(self.blocks))
        sample = h.replace(self.output_layer(F.layer_norm(h.feats.float(), h.feats.shape[-1:]).to(self.output_layer.weight.dtype)))
        return SparseDecoderOutput(sample, subs) if return_dict else (sample, subs)

    def upsample(self, x: SparseTensor, times: int) -> torch.Tensor:
        """
        Run only the first upsampling steps, to find which finer voxels exist without decoding the rest. The cascade
        uses it to find the voxels of the second shape sampling.

        Args:
            x ([`SparseTensor`]):
                The latent on the occupied voxels.
            times (`int`):
                The number of upsampling steps to run. Each doubles the resolution.

        Returns:
            `torch.Tensor` of shape `(num_voxels, 4)`: The voxel coordinates `[batch, x, y, z]` after `times` steps.
        """
        h, _ = self._run(x, None, times)
        return h.coords
