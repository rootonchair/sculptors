"""TriFlow flow transformer: the TRELLIS structured-latent flow model conditioned on a shape, a face count and a quad ratio.

Port of ``ShapeConditionedSlatFlowModel`` from https://github.com/DerKleineLi/triflow. Parameter names match the
original checkpoint (the TRELLIS model sits under ``flow_model``), so its weights load unchanged.
"""

from __future__ import annotations

from typing import Sequence, Tuple, Union

import torch
import torch.nn as nn

from ...configuration_utils import register_to_config
from ...sparse.tensor import SparseTensor
from ..modeling_outputs import TransformerOutput
from ..modeling_utils import ModelMixin
from .transformer_trellis import TrellisLatentFlowTransformer, absolute_position_embedding
from .transformer_trellis2 import _TimestepEmbedder


class _ScalarEmbedder(nn.Module):
    """A timestep embedder applied to a scalar condition mapped into the timestep range `[0, 1000]`."""

    def __init__(self, dim: int):
        super().__init__()
        self.scalar_embedder = _TimestepEmbedder(dim)

    def scale(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.scalar_embedder(self.scale(x.float()))


class _FaceCountEmbedder(_ScalarEmbedder):
    """`log(face_count + 1)`, scaled so that `max_face_count` maps to 1000."""

    def __init__(self, dim: int, max_face_count: float = 1e6):
        super().__init__(dim)
        self.register_buffer("scale_factor", 1000.0 / torch.log(torch.tensor(max_face_count + 1, dtype=torch.float32)))

    def scale(self, x: torch.Tensor) -> torch.Tensor:
        return self.scale_factor * torch.log(x + 1)


class _QuadRatioEmbedder(_ScalarEmbedder):
    """A ratio in `[0, 1]` times 1000."""

    def scale(self, x: torch.Tensor) -> torch.Tensor:
        return x * 1000.0


class _SparseConditionEmbedder(nn.Module):
    """A linear map of the shape latent plus a sinusoidal embedding of its voxel coordinates."""

    def __init__(self, in_channels: int, dim: int):
        super().__init__()
        self.cond_proj = nn.Linear(in_channels, dim)

    def forward(self, x: SparseTensor) -> torch.Tensor:
        return self.cond_proj(x.feats) + absolute_position_embedding(x.coords[:, 1:], self.cond_proj.out_features)


class TriFlowTransformer(ModelMixin):
    """
    The flow transformer of TriFlow, introduced in [TriFlow: Generating Artist-Like 3D Mesh Topology via
    Nearest-Vertex Vector Fields](https://huggingface.co/papers/2606.20131).

    It samples the latent of a nearest-vertex vector field on the voxels of a shape. The model is TRELLIS's
    structured-latent flow transformer ([`TrellisLatentFlowTransformer`]) whose cross-attention reads a condition
    on voxels: every voxel of the shape's SDF latent becomes a token made of its projected latent, its position,
    and the embeddings of the target face count and quad ratio of the sample.

    Parameters:
        resolution (`int`, defaults to 64):
            The side of the voxel grid of the latents.
        in_channels (`int`, defaults to 16):
            The number of channels of the latent, in.
        out_channels (`int`, defaults to 16):
            The number of channels of the latent, out.
        model_channels (`int`, defaults to 768):
            The number of channels of the tokens inside the transformer.
        cond_channels (`int`, defaults to 768):
            The number of channels of the condition tokens.
        num_blocks (`int`, defaults to 12):
            The number of transformer blocks.
        num_heads (`int`, defaults to 12):
            The number of attention heads.
        mlp_ratio (`float`, defaults to 4.0):
            The ratio of the width of a block's MLP to `model_channels`.
        patch_size (`int`, defaults to 2):
            How far the voxels are pooled down before the transformer: a power of two.
        num_io_res_blocks (`int`, defaults to 2):
            The number of convolution blocks per level on each side, the pooling one included.
        io_block_channels (`Sequence[int]`, defaults to `(128,)`):
            The number of channels of the convolution blocks, one value per level.
        qk_rms_norm (`bool`, defaults to `True`):
            Whether queries and keys of the self-attention are normalised.
        qk_rms_norm_cross (`bool`, defaults to `False`):
            Whether queries and keys of the cross-attention are normalised.
        shape_latent_channels (`int`, defaults to 16):
            The number of channels of the shape's SDF latent.
        max_face_count (`float`, defaults to 1e6):
            The face count the face-count embedding maps to the end of the timestep range.
    """

    @register_to_config
    def __init__(self, resolution: int = 64, in_channels: int = 16, out_channels: int = 16, model_channels: int = 768,
                 cond_channels: int = 768, num_blocks: int = 12, num_heads: int = 12, mlp_ratio: float = 4.0, patch_size: int = 2,
                 num_io_res_blocks: int = 2, io_block_channels: Sequence[int] = (128,), qk_rms_norm: bool = True,
                 qk_rms_norm_cross: bool = False, shape_latent_channels: int = 16, max_face_count: float = 1e6):
        super().__init__()
        self.flow_model = TrellisLatentFlowTransformer(
            resolution=resolution, in_channels=in_channels, out_channels=out_channels, model_channels=model_channels,
            cond_channels=cond_channels, num_blocks=num_blocks, num_heads=num_heads, mlp_ratio=mlp_ratio,
            patch_size=patch_size, num_io_res_blocks=num_io_res_blocks, io_block_channels=io_block_channels,
            qk_rms_norm=qk_rms_norm, qk_rms_norm_cross=qk_rms_norm_cross)
        self.face_count_embedder = _FaceCountEmbedder(cond_channels, max_face_count)
        self.quad_ratio_embedder = _QuadRatioEmbedder(cond_channels)
        self.sdf_latent_embedder = _SparseConditionEmbedder(shape_latent_channels, cond_channels)
        self.cond_out_proj = nn.Linear(3 * cond_channels, cond_channels)
        self.cond_out_norm = nn.LayerNorm(cond_channels)

    def condition(self, shape_latents: SparseTensor, face_count: torch.Tensor, quad_ratio: torch.Tensor) -> SparseTensor:
        """
        The condition tokens the cross-attention reads.

        Args:
            shape_latents ([`SparseTensor`]):
                The SDF latent of each sample's shape.
            face_count (`torch.Tensor` of shape `(batch_size,)`):
                The target face count of each sample.
            quad_ratio (`torch.Tensor` of shape `(batch_size,)`):
                The target share of the triangles that pair into quads, in `[0, 1]`, of each sample.

        Returns:
            [`SparseTensor`]: One token of `cond_channels` channels on every voxel of `shape_latents`.
        """
        dtype = self.cond_out_proj.weight.dtype
        batch = shape_latents.coords[:, 0].long()
        scalars = torch.cat([self.face_count_embedder(face_count.reshape(-1)), self.quad_ratio_embedder(quad_ratio.reshape(-1))], -1)
        tokens = torch.cat([self.sdf_latent_embedder(shape_latents.replace(shape_latents.feats.to(dtype))), scalars[batch]], -1)
        return shape_latents.replace(self.cond_out_norm(self.cond_out_proj(tokens)))

    def forward(self, hidden_states: SparseTensor, timestep: torch.Tensor, shape_latents: SparseTensor,
                face_count: torch.Tensor, quad_ratio: torch.Tensor, return_dict: bool = True
                ) -> Union[TransformerOutput, Tuple[SparseTensor]]:
        """
        Args:
            hidden_states ([`SparseTensor`]):
                The noisy latent of the nearest-vertex field, with `in_channels` channels.
            timestep (`torch.Tensor`):
                The timestep in `[0, 1000]`: a scalar, or one value per sample.
            shape_latents ([`SparseTensor`]):
                The SDF latent of each sample's shape, from the SDF VAE. Its voxels need not be those of
                `hidden_states`.
            face_count (`torch.Tensor` of shape `(batch_size,)`):
                The target face count of each sample.
            quad_ratio (`torch.Tensor` of shape `(batch_size,)`):
                The target quad ratio of each sample, in `[0, 1]`.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return a [`TransformerOutput`] instead of a plain tuple.

        Returns:
            [`TransformerOutput`] or `tuple`: The predicted velocity, a [`SparseTensor`] on the voxels of
            `hidden_states` with `out_channels` channels: as `sample`, or as the only element of a tuple.
        """
        context = self.condition(shape_latents, face_count, quad_ratio)
        return self.flow_model(hidden_states, timestep, context, return_dict=return_dict)
