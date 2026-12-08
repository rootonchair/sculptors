"""Direct3D-S2 sparse VAE: features on the voxels of a fine grid to a latent on a grid eight times coarser, and back.

Port of ``SparseSDFVAE`` from https://github.com/DreamTechAI/Direct3D-S2 (MIT), with the two changes TriFlow
(https://github.com/DerKleineLi/triflow) makes to it for its SDF and nearest-vertex-field VAEs: any number of
input and output channels with per-level channel divisors, and a decoder that can be told which voxels to keep at
each level. Parameter names and layouts match the original checkpoints, whose convolutions are torchsparse layers,
so their weights load unchanged.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...configuration_utils import register_to_config
from ...sparse import ops as sparse_ops
from ...sparse.nn import SparseActivation, SparseGroupNorm
from ...sparse.tensor import SparseTensor
from ..modeling_outputs import DecoderOutput, EncoderOutput
from ..modeling_utils import ModelMixin
from ..transformers.transformer_trellis import absolute_position_embedding, downsample_mean
from .autoencoder_trellis import _WindowBlock


class _TorchsparseConv3d(nn.Module):
    """Submanifold convolution with the parameters named and laid out as the original's torchsparse layer:
    ``conv.kernel`` (k^3, in, out) with the kernel offsets ordered x fastest, or (in, out) for a 1^3 kernel, and
    ``conv.bias``."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Module()
        shape = (in_channels, out_channels) if kernel_size == 1 else (kernel_size ** 3, in_channels, out_channels)
        self.conv.kernel = nn.Parameter(torch.empty(shape))
        self.conv.bias = nn.Parameter(torch.zeros(out_channels))
        nn.init.normal_(self.conv.kernel, std=(kernel_size ** 3 * in_channels) ** -0.5)

    def forward(self, x: SparseTensor) -> SparseTensor:
        kernel = self.conv.kernel
        # torchsparse has no autocast rule: it computes in float16 when the input or the kernel is, and returns the
        # kernel's dtype. Under float16 autocast, or for float16 input, the same here: inputs and the sum rounded
        # through float16, the result in the kernel's dtype.
        half = x.feats.dtype == torch.float16 or kernel.dtype == torch.float16 or (
            torch.is_autocast_enabled(x.device.type) and torch.get_autocast_dtype(x.device.type) == torch.float16)
        dtype = kernel.dtype
        feats = x.feats.half().to(dtype) if half else x.feats.to(dtype)
        if half:
            kernel = kernel.half().to(dtype)
        with torch.autocast(x.device.type, enabled=False):
            if self.kernel_size == 1:
                out = feats @ kernel
            else:
                k = self.kernel_size
                # torchsparse counts the offsets x fastest, ``sparse_conv3d`` z fastest
                weight = kernel.reshape(k, k, k, *kernel.shape[1:]).permute(2, 1, 0, 3, 4).reshape(kernel.shape)
                out = sparse_ops.sparse_conv3d(x.replace(feats), weight, None, k).feats
            if half:
                out = out.half().to(dtype)
        return x.replace(out + self.conv.bias) if self.kernel_size == 1 else \
            SparseTensor(x.coords, out + self.conv.bias, x.resolution, x.batch_size, x._cache)


def _silu() -> SparseActivation:
    return SparseActivation(nn.SiLU())


class _DownBlock(nn.Module):
    """Norm and SiLU, pool every 2^3 block of voxels onto one, then two convolutions with a skip.

    The pooling is the original's ``scatter_reduce(..., reduce="mean")`` onto zeros, which counts the starting zero:
    a block of ``n`` voxels gives their sum over ``n + 1``. The released weights were trained with it."""

    def __init__(self, channels: int, out_channels: int, num_groups: int = 32):
        super().__init__()
        self.act_layers = nn.Sequential(SparseGroupNorm(num_groups, channels), _silu())
        self.out_layers = nn.Sequential(_TorchsparseConv3d(channels, out_channels), SparseGroupNorm(num_groups, out_channels),
                                        _silu(), _TorchsparseConv3d(out_channels, out_channels))
        self.skip_connection = _TorchsparseConv3d(channels, out_channels, 1) if out_channels != channels else nn.Identity()

    def forward(self, x: SparseTensor) -> SparseTensor:
        h = downsample_mean(self.act_layers(x))[0]
        x = downsample_mean(x)[0]
        h = self.out_layers(h)
        return h.replace(h.feats + self.skip_connection(x).feats)


class _SubdivideBlock(nn.Module):
    """Convolution and SiLU, split every voxel into eight, convolution and SiLU. With ``reference`` (M, 4), only
    the children listed there are kept."""

    def __init__(self, channels: int, out_channels: int):
        super().__init__()
        self.act_layers = nn.Sequential(_TorchsparseConv3d(channels, out_channels), _silu())
        self.out_layers = nn.Sequential(_TorchsparseConv3d(out_channels, out_channels), _silu())

    def forward(self, x: SparseTensor, reference: Optional[torch.Tensor] = None) -> SparseTensor:
        return self.out_layers(sparse_ops.sparse_subdivide(self.act_layers(x), 2, reference))


class _Encoder(nn.Module):
    def __init__(self, in_channels: int, model_channels: int, latent_channels: int, num_blocks: int, num_heads: int,
                 mlp_ratio: float, window_size: int, channel_down_factors: Sequence[int]):
        super().__init__()
        widths = [model_channels // f for f in reversed(channel_down_factors)] + [model_channels]
        self.input_layer1 = nn.Linear(in_channels, widths[0])
        self.downsample = nn.ModuleList(_DownBlock(a, b) for a, b in zip(widths, widths[1:]))
        self.input_layer = nn.Linear(model_channels, model_channels)
        self.blocks = nn.ModuleList(_WindowBlock(model_channels, num_heads, mlp_ratio, window_size, window_size // 2 * (i % 2))
                                    for i in range(num_blocks))
        self.out_layer = nn.Linear(model_channels, 2 * latent_channels)

    def forward(self, x: SparseTensor) -> SparseTensor:
        h = x.replace(self.input_layer1(x.feats))
        for block in self.downsample:
            h = block(h)
        h = h.replace(self.input_layer(h.feats) + absolute_position_embedding(h.coords[:, 1:], h.feats.shape[1]))
        for block in self.blocks:
            h = block(h)
        return h.replace(self.out_layer(F.layer_norm(h.feats, h.feats.shape[-1:])))


class _Decoder(nn.Module):
    def __init__(self, out_channels: int, model_channels: int, latent_channels: int, num_blocks: int, num_heads: int,
                 mlp_ratio: float, window_size: int, channel_down_factors: Sequence[int], out_activation: str):
        super().__init__()
        widths = [model_channels] + [model_channels // f for f in channel_down_factors]
        self.input_layer = nn.Linear(latent_channels, model_channels)
        self.blocks = nn.ModuleList(_WindowBlock(model_channels, num_heads, mlp_ratio, window_size, window_size // 2 * (i % 2))
                                    for i in range(num_blocks))
        self.upsample = nn.ModuleList(_SubdivideBlock(a, b) for a, b in zip(widths, widths[1:]))
        self.out_layer = nn.Linear(widths[-1], out_channels)
        self.out_activation = out_activation

    def forward(self, z: SparseTensor, voxel_coords: Optional[torch.Tensor] = None) -> SparseTensor:
        h = z.replace(self.input_layer(z.feats) + absolute_position_embedding(z.coords[:, 1:], self.input_layer.out_features))
        for block in self.blocks:
            h = block(h)
        levels = len(self.upsample)
        for i, block in enumerate(self.upsample):
            reference = None
            if voxel_coords is not None:
                factor = 2 ** (levels - 1 - i)
                reference = voxel_coords if factor == 1 else sparse_ops.downsample_coords(voxel_coords, factor)[0]
            h = block(h, reference)
        out = self.out_layer(h.feats)
        return h.replace(torch.tanh(out) if self.out_activation == "tanh" else out)


class Direct3DS2SparseVAE(ModelMixin):
    """
    The sparse VAE of Direct3D-S2, introduced in [Direct3D-S2: Gigascale 3D Generation Made Easy with Spatial
    Sparse Attention](https://huggingface.co/papers/2505.17412), as TriFlow uses it for its SDF and its
    nearest-vertex-field VAEs ([TriFlow: Generating Artist-Like 3D Mesh Topology via Nearest-Vertex Vector
    Fields](https://huggingface.co/papers/2606.20131)).

    The encoder takes features on the occupied voxels of a grid of `resolution * 2^len(encoder_channel_down_factors)`,
    pools them down to `resolution` through convolution blocks, and runs a transformer with attention inside shifted
    windows on the pooled voxels. The decoder runs a transformer of the same kind on the latent and splits every
    voxel into eight once per level of `decoder_channel_down_factors`, back to the fine grid.

    Parameters:
        in_channels (`int`, defaults to 1):
            The number of channels of the encoder's input.
        out_channels (`int`, defaults to 1):
            The number of channels of the decoder's output.
        latent_channels (`int`, defaults to 16):
            The number of channels of the latent.
        resolution (`int`, defaults to 64):
            The side of the grid of the latent.
        encoder_channels (`int`, defaults to 512):
            The number of channels of the encoder's transformer.
        encoder_blocks (`int`, defaults to 4):
            The number of transformer blocks of the encoder.
        encoder_heads (`int`, defaults to 8):
            The number of attention heads of the encoder.
        encoder_channel_down_factors (`Sequence[int]`, defaults to `(4, 8, 16)`):
            One value per pooling level: the encoder's channels at that level are `encoder_channels` divided by it,
            the finest level last.
        decoder_channels (`int`, defaults to 512):
            The number of channels of the decoder's transformer.
        decoder_blocks (`int`, defaults to 4):
            The number of transformer blocks of the decoder.
        decoder_heads (`int`, defaults to 8):
            The number of attention heads of the decoder.
        decoder_channel_down_factors (`Sequence[int]`, defaults to `(4, 8, 16)`):
            One value per upsampling level: the decoder's channels after it are `decoder_channels` divided by it,
            the finest level last.
        mlp_ratio (`float`, defaults to 4.0):
            The ratio of the width of a block's MLP to its channels.
        window_size (`int`, defaults to 8):
            The side of the attention windows, in voxels of the latent grid.
        out_activation (`str`, defaults to `"tanh"`):
            `"tanh"` or `"identity"`: what the decoder's output goes through.
    """

    @register_to_config
    def __init__(self, in_channels: int = 1, out_channels: int = 1, latent_channels: int = 16, resolution: int = 64,
                 encoder_channels: int = 512, encoder_blocks: int = 4, encoder_heads: int = 8,
                 encoder_channel_down_factors: Sequence[int] = (4, 8, 16), decoder_channels: int = 512,
                 decoder_blocks: int = 4, decoder_heads: int = 8, decoder_channel_down_factors: Sequence[int] = (4, 8, 16),
                 mlp_ratio: float = 4.0, window_size: int = 8, out_activation: str = "tanh"):
        super().__init__()
        if out_activation not in ("tanh", "identity"):
            raise ValueError(f"unknown out_activation {out_activation!r}")
        self.latent_channels = latent_channels
        self.encoder = _Encoder(in_channels, encoder_channels, latent_channels, encoder_blocks, encoder_heads, mlp_ratio,
                                window_size, encoder_channel_down_factors)
        self.decoder = _Decoder(out_channels, decoder_channels, latent_channels, decoder_blocks, decoder_heads, mlp_ratio,
                                window_size, decoder_channel_down_factors, out_activation)

    @property
    def upsampling_factor(self) -> int:
        """`int`: The side of the fine grid over the side of the latent grid."""
        return 2 ** len(self.decoder.upsample)

    def encode(self, x: SparseTensor, generator: Optional[torch.Generator] = None, sample_posterior: bool = False,
               return_dict: bool = True) -> Union[EncoderOutput, Tuple[SparseTensor]]:
        """
        Encode features on the voxels of the fine grid.

        Args:
            x ([`SparseTensor`]):
                `in_channels` features on the occupied voxels of the fine grid.
            generator (`torch.Generator`, *optional*):
                The source of randomness for sampling the posterior.
            sample_posterior (`bool`, *optional*, defaults to `False`):
                Whether to sample from the posterior. `False` returns its mean, as TriFlow does at inference.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return a [`EncoderOutput`] instead of a plain tuple.

        Returns:
            [`EncoderOutput`] or `tuple`: A [`SparseTensor`] with `latent_channels` channels on the voxels of the
            latent grid that contain an input voxel, in the order of their coordinates: as `latents`, or as the
            only element of a tuple.
        """
        h = self.encoder(x.replace(x.feats.to(self.dtype)))
        mean, logvar = h.feats.chunk(2, -1)
        if sample_posterior:
            std = torch.exp(0.5 * logvar.clamp(-30.0, 20.0))
            mean = mean + std * torch.randn(mean.shape, generator=generator, device=mean.device, dtype=mean.dtype)
        latents = h.replace(mean)
        return EncoderOutput(latents) if return_dict else (latents,)

    def decode(self, latents: SparseTensor, voxel_coords: Optional[torch.Tensor] = None, return_dict: bool = True
               ) -> Union[DecoderOutput, Tuple[SparseTensor]]:
        """
        Decode a latent to features on the fine grid.

        Args:
            latents ([`SparseTensor`]):
                The latent, with `latent_channels` channels on voxels of the latent grid.
            voxel_coords (`torch.Tensor` of shape `(num_voxels, 4)`, *optional*):
                The voxels of the fine grid to decode, as `[batch, x, y, z]` rows. At every level the decoder keeps
                only the voxels that contain one of them, as TriFlow's decoder does; each must lie in a voxel of
                `latents`. Without it, every voxel is split into eight at every level.

        Returns:
            [`DecoderOutput`] or `tuple`: A [`SparseTensor`] with `out_channels` channels: on `voxel_coords`, in
            their order, when given; otherwise on all the children. As `sample`, or as the only element of a tuple.
        """
        sample = self.decoder(latents.replace(latents.feats.to(self.dtype)), voxel_coords)
        if voxel_coords is not None:
            rows = sample.lookup(voxel_coords)
            if (rows < 0).any():
                raise ValueError(f"{int((rows < 0).sum())} of the voxel_coords lie outside the voxels of the latents")
            sample = SparseTensor(voxel_coords, sample.feats[rows], sample.resolution, sample.batch_size)
        return DecoderOutput(sample) if return_dict else (sample,)

    def forward(self, x: SparseTensor, return_dict: bool = True) -> Union[DecoderOutput, Tuple[SparseTensor]]:
        """Encode `x` to the mean of the posterior and decode it back onto the voxels of `x`."""
        return self.decode(self.encode(x).latents, x.coords, return_dict=return_dict)
