"""TRELLIS mesh decoder: a structured latent on voxels to FlexiCubes features on a four times finer grid.

Port of ``SLatMeshDecoder`` from https://github.com/microsoft/TRELLIS (MIT). Parameter names match the original
checkpoint. The mesh itself is extracted from the features by ``sculptors.geom.sparse_flexicubes_to_mesh``,
which a mesh processor calls; the decoder stops at the features.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...configuration_utils import register_to_config
from ...sparse import ops as sparse_ops
from ...sparse.nn import SparseGroupNorm
from ...sparse.tensor import SparseTensor
from ..modeling_outputs import DecoderOutput
from ..modeling_utils import ModelMixin
from ..transformers.transformer_trellis import _layer_norm32, _SparseAttention, _SparseConv3d, absolute_position_embedding
from ..transformers.transformer_trellis2 import _FeedForward

# The features of one voxel, in the order the decoder outputs them: per corner the signed field and a deformation,
# the FlexiCubes weights of the cube, and per corner a colour and a normal (the last only with ``use_color``).
FLEXICUBES_LAYOUT = {"sdf": (8, 1), "deform": (8, 3), "weights": (21,), "color": (8, 6)}


class _WindowBlock(nn.Module):
    """Self-attention within cubic windows of voxels, then an MLP. Every other block shifts the windows by half."""

    def __init__(self, dim: int, heads: int, mlp_ratio: float, window_size: int, shift: int):
        super().__init__()
        self.window_size, self.shift = window_size, shift
        self.attn = _SparseAttention(dim, heads)
        self.mlp = _FeedForward(dim, int(dim * mlp_ratio))

    def forward(self, x: SparseTensor) -> SparseTensor:
        key = ("attn", "windowed", self.window_size, self.shift, 0)
        if key not in x._cache:
            x._cache[key] = sparse_ops.attention_groups(x, "windowed", self.window_size, self.shift)
        feats = x.feats + self.attn(_layer_norm32(x.feats), x.coords[:, 0].long(), group=x._cache[key])
        return x.replace(feats + self.mlp(_layer_norm32(feats)))


class _SubdivideBlock(nn.Module):
    """Split every voxel into eight and convolve, with a skip: one doubling of the resolution."""

    def __init__(self, channels: int, out_channels: int, num_groups: int = 32):
        super().__init__()
        self.act_layers = nn.Sequential(SparseGroupNorm(num_groups, channels), nn.SiLU())
        # named as in the original, where indices 2 is the activation
        self.out_layers = nn.ModuleList([_SparseConv3d(channels, out_channels), SparseGroupNorm(num_groups, out_channels), nn.SiLU(),
                                         _SparseConv3d(out_channels, out_channels)])
        self.skip_connection = _SparseConv3d(channels, out_channels, 1) if out_channels != channels else None

    def forward(self, x: SparseTensor) -> SparseTensor:
        h = self.act_layers[0](x)
        fine = sparse_ops.sparse_subdivide(x.replace(torch.cat([F.silu(h.feats), x.feats], 1)))
        h, x = fine.replace(fine.feats[:, :h.feats.shape[1]]), fine.replace(fine.feats[:, h.feats.shape[1]:])
        h = self.out_layers[1](self.out_layers[0](h))
        h = self.out_layers[3](h.replace(F.silu(h.feats)))
        return h.replace(h.feats + (x.feats if self.skip_connection is None else self.skip_connection(x).feats))


class TrellisMeshDecoder(ModelMixin):
    """
    The mesh decoder of TRELLIS, introduced in [Structured 3D Latents for Scalable and Versatile 3D
    Generation](https://huggingface.co/papers/2412.01506).

    It turns the structured latent, a few channels on each occupied voxel of a `resolution^3` grid, into the
    features FlexiCubes extracts a mesh from, on the voxels of a grid four times finer. A transformer with
    attention inside shifted windows runs on the input voxels, and two convolution blocks each split every voxel
    into eight.

    Parameters:
        resolution (`int`, defaults to 64):
            The side of the grid of the latent. The output is on a grid of four times that.
        model_channels (`int`, defaults to 768):
            The number of channels of the tokens inside the transformer.
        latent_channels (`int`, defaults to 8):
            The number of channels of the latent.
        num_blocks (`int`, defaults to 12):
            The number of transformer blocks.
        num_heads (`int`, defaults to 12):
            The number of attention heads.
        mlp_ratio (`float`, defaults to 4.0):
            The ratio of the width of a block's MLP to `model_channels`.
        window_size (`int`, defaults to 8):
            The side of the attention windows, in voxels.
        use_color (`bool`, defaults to `True`):
            Whether the features hold a colour and a normal for every corner.
        latent_mean (`Sequence[float]`, *optional*):
            The mean of each latent channel over the training set. The flow model works on the normalised latent.
        latent_std (`Sequence[float]`, *optional*):
            The standard deviation of each latent channel.
        torso_dtype (`str`, *optional*):
            The precision the weights were released for, `"float16"` for the released checkpoint. Casting to it
            with [`~ModelMixin.cast`] puts the linear and convolution layers of the blocks in that dtype and
            keeps the input and output layers and the norms in float32.
    """

    _torso = ("blocks", "upsample")
    _torso_layers = (nn.Linear, _SparseConv3d)

    @register_to_config
    def __init__(self, resolution: int = 64, model_channels: int = 768, latent_channels: int = 8, num_blocks: int = 12,
                 num_heads: int = 12, mlp_ratio: float = 4.0, window_size: int = 8, use_color: bool = True,
                 latent_mean: Optional[Sequence[float]] = None, latent_std: Optional[Sequence[float]] = None,
                 torso_dtype: Optional[str] = None):
        super().__init__()
        self.resolution, self.model_channels = resolution, model_channels
        self.layout = {k: v for k, v in FLEXICUBES_LAYOUT.items() if use_color or k != "color"}
        self.out_channels = sum(int(torch.tensor(shape).prod()) for shape in self.layout.values())
        self.input_layer = nn.Linear(latent_channels, model_channels)
        self.blocks = nn.ModuleList(_WindowBlock(model_channels, num_heads, mlp_ratio, window_size, window_size // 2 * (i % 2))
                                    for i in range(num_blocks))
        self.upsample = nn.ModuleList([_SubdivideBlock(model_channels, model_channels // 4),
                                       _SubdivideBlock(model_channels // 4, model_channels // 8)])
        self.out_layer = nn.Linear(model_channels // 8, self.out_channels)

    def denormalize(self, latents: torch.Tensor) -> torch.Tensor:
        """
        Turn a latent as the flow model produces it into the latent the decoder takes.

        Args:
            latents (`torch.Tensor` of shape `(num_voxels, latent_channels)`):
                The normalised latent.

        Returns:
            `torch.Tensor`: The latent times the standard deviation plus the mean of the config, or unchanged
            when the config has none.
        """
        if self.config.latent_mean is None:
            return latents
        mean, std = (torch.tensor(self.config[k], device=latents.device, dtype=latents.dtype) for k in ("latent_mean", "latent_std"))
        return latents * std + mean

    def forward(self, x: SparseTensor, return_dict: bool = True) -> Union[DecoderOutput, Tuple[SparseTensor]]:
        """
        Decode a structured latent to FlexiCubes features.

        Args:
            x ([`SparseTensor`]):
                The latent on the occupied voxels of the `resolution^3` grid, not normalised (see
                [`~TrellisMeshDecoder.denormalize`]).
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return a [`DecoderOutput`] instead of a plain tuple.

        Returns:
            [`DecoderOutput`] or `tuple`: A [`SparseTensor`] on the voxels of the four times finer grid: as
            `sample`, or as the only element of a tuple. Its channels are laid out as the `layout` attribute
            says: per corner of the voxel the signed field and a deformation, then the 21 FlexiCubes weights,
            then per corner a colour and a normal.
        """
        dtype, torso = self.input_layer.weight.dtype, self.torso_dtype
        feats = self.input_layer(x.feats.to(dtype)) + absolute_position_embedding(x.coords[:, 1:], self.model_channels)
        h = x.replace(feats.to(torso))
        for block in self.blocks:
            h = block(h)
        for block in self.upsample:
            h = block(h)
        sample = h.replace(self.out_layer(h.feats.to(dtype)))
        return DecoderOutput(sample) if return_dict else (sample,)

    def split(self, feats: torch.Tensor) -> dict:
        """
        Cut the features of the decoder into their parts.

        Args:
            feats (`torch.Tensor` of shape `(num_voxels, out_channels)`):
                The features of the output.

        Returns:
            `dict`: `sdf` of shape `(num_voxels, 8, 1)`, `deform` `(num_voxels, 8, 3)`, `weights`
            `(num_voxels, 21)` and, with colours, `color` `(num_voxels, 8, 6)`.
        """
        out, start = {}, 0
        for name, shape in self.layout.items():
            size = int(torch.tensor(shape).prod())
            out[name] = feats[:, start:start + size].reshape(-1, *shape)
            start += size
        return out
