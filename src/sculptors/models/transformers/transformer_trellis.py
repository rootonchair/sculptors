"""TRELLIS flow transformers: the structure model on a dense grid and the structured-latent model on voxels.

Port of ``SparseStructureFlowModel`` and ``SLatFlowModel`` from https://github.com/microsoft/TRELLIS (MIT).
Parameter names match the original checkpoints, so their weights load unchanged. This is the first TRELLIS,
which TRELLIS.2 grew out of: the blocks are the same except that the positions are absolute sinusoidal
embeddings added to the tokens, and that every block has its own timestep modulation.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...configuration_utils import register_to_config
from ...sparse import ops as sparse_ops
from ...sparse.tensor import SparseTensor
from ..modeling_outputs import TransformerOutput
from ..modeling_utils import ModelMixin
from .transformer_trellis2 import _FeedForward, _RMSNorm, _TimestepEmbedder


def _layer_norm32(x: torch.Tensor, norm: Optional[nn.LayerNorm] = None) -> torch.Tensor:
    """Layer norm (eps 1e-6) computed in float32 whatever the dtype of ``x``; without ``norm`` it has no learned scale."""
    if norm is None:
        return F.layer_norm(x.float(), x.shape[-1:], eps=1e-6).to(x.dtype)
    return F.layer_norm(x.float(), x.shape[-1:], norm.weight.float(), norm.bias.float(), norm.eps).to(x.dtype)


def absolute_position_embedding(coords: torch.Tensor, channels: int) -> torch.Tensor:
    """Sinusoidal embedding (N, channels) of integer coordinates (N, 3): per axis the sines then the cosines of
    ``channels // 6`` frequencies, zero-padded to ``channels``. Computed on the device of ``coords``, as the original does."""
    freq_dim = channels // coords.shape[-1] // 2
    freqs = (1.0 / (10000 ** (torch.arange(freq_dim, dtype=torch.float32) / freq_dim))).to(coords.device)
    angles = torch.outer(coords.reshape(-1).float(), freqs)
    embed = torch.cat([angles.sin(), angles.cos()], -1).reshape(coords.shape[0], -1)
    return F.pad(embed, (0, channels - embed.shape[1]))


class _Attention(nn.Module):
    """Self-attention over ``(batch, tokens, channels)``, or cross-attention to a context when ``context_dim`` is set."""

    def __init__(self, dim: int, heads: int, context_dim: Optional[int] = None, qk_rms_norm: bool = False):
        super().__init__()
        self.heads, self.is_cross = heads, context_dim is not None
        if self.is_cross:
            self.to_q = nn.Linear(dim, dim)
            self.to_kv = nn.Linear(context_dim, dim * 2)
        else:
            self.to_qkv = nn.Linear(dim, dim * 3)
        if qk_rms_norm:
            self.q_rms_norm = _RMSNorm(dim // heads, heads)
            self.k_rms_norm = _RMSNorm(dim // heads, heads)
        self.qk_rms_norm = qk_rms_norm
        self.to_out = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, context: Optional[torch.Tensor] = None) -> torch.Tensor:
        b, n, _ = x.shape
        if self.is_cross:
            q = self.to_q(x).reshape(b, n, self.heads, -1)
            k, v = self.to_kv(context).reshape(b, context.shape[1], 2, self.heads, -1).unbind(2)
        else:
            q, k, v = self.to_qkv(x).reshape(b, n, 3, self.heads, -1).unbind(2)
        if self.qk_rms_norm:
            q, k = self.q_rms_norm(q), self.k_rms_norm(k)
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return self.to_out(out.transpose(1, 2).reshape(b, n, -1))


class _Block(nn.Module):
    """Self-attention, cross-attention to the condition, MLP. The timestep sets shift, scale and gate of the first
    and the last through the block's own modulation layer."""

    def __init__(self, dim: int, context_dim: int, heads: int, mlp_ratio: float, qk_rms_norm: bool, qk_rms_norm_cross: bool):
        super().__init__()
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)  # the other two norms have no parameters
        self.self_attn = _Attention(dim, heads, qk_rms_norm=qk_rms_norm)
        self.cross_attn = _Attention(dim, heads, context_dim, qk_rms_norm=qk_rms_norm_cross)
        self.mlp = _FeedForward(dim, int(dim * mlp_ratio))
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))

    def forward(self, x: torch.Tensor, temb: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """``x`` (B, N, C); ``temb`` (B, C); ``context`` (B, L, context_dim)."""
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = self.adaLN_modulation(temb)[:, None].chunk(6, -1)
        x = x + gate_a * self.self_attn(_layer_norm32(x) * (1 + scale_a) + shift_a)
        x = x + self.cross_attn(_layer_norm32(x, self.norm2), context)
        return x + gate_m * self.mlp(_layer_norm32(x) * (1 + scale_m) + shift_m)


class TrellisStructureFlowTransformer(ModelMixin):
    """
    The flow transformer of the structure stage of TRELLIS, introduced in [Structured 3D Latents for Scalable and
    Versatile 3D Generation](https://huggingface.co/papers/2412.01506).

    A transformer over the cells of a dense latent grid, with absolute position embeddings and cross-attention
    to the condition tokens (text tokens for the text models).

    Parameters:
        resolution (`int`, defaults to 16):
            The side of the latent grid.
        in_channels (`int`, defaults to 8):
            The number of channels of the latent, in.
        out_channels (`int`, defaults to 8):
            The number of channels of the latent, out.
        model_channels (`int`, defaults to 1280):
            The number of channels of the tokens inside the transformer.
        cond_channels (`int`, defaults to 768):
            The number of channels of the condition tokens.
        num_blocks (`int`, defaults to 28):
            The number of transformer blocks.
        num_heads (`int`, defaults to 16):
            The number of attention heads.
        mlp_ratio (`float`, defaults to 4.0):
            The ratio of the width of a block's MLP to `model_channels`.
        patch_size (`int`, defaults to 1):
            The side of the cube of latent cells that makes one token.
        qk_rms_norm (`bool`, defaults to `True`):
            Whether queries and keys of the self-attention are normalised.
        qk_rms_norm_cross (`bool`, defaults to `True`):
            Whether queries and keys of the cross-attention are normalised.
        torso_dtype (`str`, *optional*):
            The precision the weights were released for, `"float16"` for the released checkpoints. Casting to it
            with [`~ModelMixin.cast`] puts the linear layers of the blocks in that dtype and keeps the input,
            timestep and output layers in float32.
    """

    _torso = ("blocks",)

    @register_to_config
    def __init__(self, resolution: int = 16, in_channels: int = 8, out_channels: int = 8, model_channels: int = 1280,
                 cond_channels: int = 768, num_blocks: int = 28, num_heads: int = 16, mlp_ratio: float = 4.0, patch_size: int = 1,
                 qk_rms_norm: bool = True, qk_rms_norm_cross: bool = True, torso_dtype: Optional[str] = None):
        super().__init__()
        self.resolution, self.in_channels, self.out_channels, self.patch_size = resolution, in_channels, out_channels, patch_size
        self.t_embedder = _TimestepEmbedder(model_channels)
        g = torch.arange(resolution // patch_size)
        grid = torch.stack(torch.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
        self.register_buffer("pos_emb", absolute_position_embedding(grid, model_channels))  # stored in the checkpoints
        self.input_layer = nn.Linear(in_channels * patch_size ** 3, model_channels)
        self.blocks = nn.ModuleList(_Block(model_channels, cond_channels, num_heads, mlp_ratio, qk_rms_norm, qk_rms_norm_cross)
                                    for _ in range(num_blocks))
        self.out_layer = nn.Linear(model_channels, out_channels * patch_size ** 3)

    def forward(self, hidden_states: torch.Tensor, timestep: torch.Tensor, encoder_hidden_states: torch.Tensor,
                return_dict: bool = True) -> Union[TransformerOutput, Tuple[torch.Tensor]]:
        """
        Args:
            hidden_states (`torch.Tensor` of shape `(batch_size, in_channels, resolution, resolution, resolution)`):
                The noisy structure latent.
            timestep (`torch.Tensor`):
                The timestep in `[0, 1000]`: a scalar, or one value per sample.
            encoder_hidden_states (`torch.Tensor` of shape `(batch_size, sequence_length, cond_channels)`):
                The condition tokens.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return a [`TransformerOutput`] instead of a plain tuple.

        Returns:
            [`TransformerOutput`] or `tuple`: The predicted velocity, of the shape of `hidden_states` with
            `out_channels` channels: as `sample`, or as the only element of a tuple.
        """
        b, p, n = hidden_states.shape[0], self.patch_size, self.resolution // self.patch_size
        dtype, torso = self.input_layer.weight.dtype, self.torso_dtype
        x = hidden_states.to(dtype).reshape(b, -1, n, p, n, p, n, p).permute(0, 1, 3, 5, 7, 2, 4, 6).reshape(b, -1, n ** 3)
        x = (self.input_layer(x.transpose(1, 2)) + self.pos_emb[None]).to(torso)
        timestep = torch.as_tensor(timestep, device=x.device).reshape(-1).expand(b)
        temb = self.t_embedder(timestep).to(torso)
        context = encoder_hidden_states.to(torso)
        for block in self.blocks:
            x = block(x, temb, context)
        x = self.out_layer(F.layer_norm(x.to(dtype), x.shape[-1:]))
        x = x.transpose(1, 2).reshape(b, -1, p, p, p, n, n, n).permute(0, 1, 5, 2, 6, 3, 7, 4).reshape(b, -1, n * p, n * p, n * p)
        return TransformerOutput(x) if return_dict else (x,)


# -- the model on voxels ----------------------------------------------------------
class _SparseConv3d(nn.Module):
    """Submanifold convolution with the parameters named and laid out as the original's spconv layer:
    ``conv.weight`` (out, k, k, k, in) and ``conv.bias``."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Module()
        self.conv.weight = nn.Parameter(torch.empty(out_channels, kernel_size, kernel_size, kernel_size, in_channels))
        self.conv.bias = nn.Parameter(torch.zeros(out_channels))
        nn.init.normal_(self.conv.weight, std=(kernel_size ** 3 * in_channels) ** -0.5)

    def forward(self, x: SparseTensor) -> SparseTensor:
        if self.kernel_size == 1:
            # spconv applies a 1^3 kernel as a matrix product with the weight's memory read as (in, out), not
            # (out, in) transposed. The released weights were trained through that reading, so it is kept.
            return x.replace(x.feats @ self.conv.weight.reshape(-1, self.conv.weight.shape[0]) + self.conv.bias)
        weight = self.conv.weight.reshape(self.conv.weight.shape[0], self.kernel_size ** 3, -1).permute(1, 2, 0)
        return sparse_ops.sparse_conv3d(x, weight, self.conv.bias, self.kernel_size)


def downsample_mean(x: SparseTensor, factor: int = 2) -> Tuple[SparseTensor, torch.Tensor]:
    """Pool every ``factor^3`` block of voxels onto its coarse voxel, and return with it the coarse row of every
    fine voxel.

    As in the original, the mean also counts the zero the pooled value starts from: a block of ``n`` voxels gives
    their sum over ``n + 1``. The released weights were trained with it."""
    if ("down", factor) not in x._cache:
        x._cache[("down", factor)] = sparse_ops.downsample_coords(x.coords, factor)
    coords, inverse = x._cache[("down", factor)]
    total = x.feats.new_zeros(coords.shape[0], x.feats.shape[1]).index_add_(0, inverse, x.feats)
    counts = torch.bincount(inverse, minlength=coords.shape[0]) + 1
    return SparseTensor(coords, total / counts[:, None].to(x.dtype), -(-x.resolution // factor), x.batch_size), inverse


class _SparseResBlock(nn.Module):
    """Two convolutions with a skip, modulated by the timestep; optionally after pooling down or unpooling up."""

    def __init__(self, channels: int, emb_channels: int, out_channels: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(channels, eps=1e-6)  # the second norm has no parameters
        self.conv1 = _SparseConv3d(channels, out_channels)
        self.conv2 = _SparseConv3d(out_channels, out_channels)
        self.emb_layers = nn.Sequential(nn.SiLU(), nn.Linear(emb_channels, 2 * out_channels))
        self.skip_connection = nn.Linear(channels, out_channels) if channels != out_channels else nn.Identity()

    def forward(self, x: SparseTensor, temb: torch.Tensor) -> SparseTensor:
        """``x`` already at the resolution the block works at; ``temb`` (B, emb_channels)."""
        scale, shift = self.emb_layers(temb).to(x.dtype)[x.coords[:, 0].long()].chunk(2, -1)
        h = self.conv1(x.replace(F.silu(_layer_norm32(x.feats, self.norm1))))
        h = self.conv2(h.replace(F.silu(_layer_norm32(h.feats) * (1 + scale) + shift)))
        return h.replace(h.feats + self.skip_connection(x.feats))


class _SparseAttention(nn.Module):
    """The attention of ``_Attention`` over the voxels of a sparse tensor: each sample attends within itself."""

    def __init__(self, dim: int, heads: int, context_dim: Optional[int] = None, qk_rms_norm: bool = False):
        super().__init__()
        self.heads, self.is_cross = heads, context_dim is not None
        if self.is_cross:
            self.to_q = nn.Linear(dim, dim)
            self.to_kv = nn.Linear(context_dim, dim * 2)
        else:
            self.to_qkv = nn.Linear(dim, dim * 3)
        if qk_rms_norm:
            self.q_rms_norm = _RMSNorm(dim // heads, heads)
            self.k_rms_norm = _RMSNorm(dim // heads, heads)
        self.qk_rms_norm = qk_rms_norm
        self.to_out = nn.Linear(dim, dim)

    def _normalise(self, norm: nn.Module, x: torch.Tensor) -> torch.Tensor:
        """Apply a per-head norm to ``(..., channels)`` and return the same shape."""
        return norm(x.reshape(*x.shape[:-1], self.heads, -1)).reshape(x.shape) if self.qk_rms_norm else x

    def forward(self, feats: torch.Tensor, batch: torch.Tensor, context: Union[torch.Tensor, SparseTensor, None] = None,
                group: Optional[torch.Tensor] = None) -> torch.Tensor:
        """``feats`` (N, C) with the sample index ``batch`` (N,) of every row. Self-attention runs within
        ``group`` (N,), the sample by default; cross-attention reads ``context``: tokens (B, L, context_dim), or a
        sparse tensor whose voxels are the tokens of their sample."""
        if self.is_cross:
            q = self._normalise(getattr(self, "q_rms_norm", None), self.to_q(feats))
            if isinstance(context, SparseTensor):
                k, v = self.to_kv(context.feats).chunk(2, -1)
                k = self._normalise(getattr(self, "k_rms_norm", None), k)
                out = sparse_ops.sparse_cross_attention(q, batch, k, v, self.heads, kv_batch=context.coords[:, 0].long())
                return self.to_out(out)
            k, v = self.to_kv(context).reshape(*context.shape[:2], 2, -1).unbind(2)
            out = sparse_ops.sparse_cross_attention(q, batch, self._normalise(getattr(self, "k_rms_norm", None), k), v, self.heads)
        else:
            q, k, v = self.to_qkv(feats).reshape(feats.shape[0], 3, -1).unbind(1)
            q, k = self._normalise(getattr(self, "q_rms_norm", None), q), self._normalise(getattr(self, "k_rms_norm", None), k)
            out = sparse_ops.sparse_attention(q, k, v, batch if group is None else group, self.heads)
        return self.to_out(out)


class _SparseBlock(nn.Module):
    """``_Block`` over the voxels of a sparse tensor."""

    def __init__(self, dim: int, context_dim: int, heads: int, mlp_ratio: float, qk_rms_norm: bool, qk_rms_norm_cross: bool):
        super().__init__()
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.self_attn = _SparseAttention(dim, heads, qk_rms_norm=qk_rms_norm)
        self.cross_attn = _SparseAttention(dim, heads, context_dim, qk_rms_norm=qk_rms_norm_cross)
        self.mlp = _FeedForward(dim, int(dim * mlp_ratio))
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))

    def forward(self, x: torch.Tensor, batch: torch.Tensor, temb: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = self.adaLN_modulation(temb)[batch].chunk(6, -1)
        x = x + gate_a * self.self_attn(_layer_norm32(x) * (1 + scale_a) + shift_a, batch)
        x = x + self.cross_attn(_layer_norm32(x, self.norm2), batch, context)
        return x + gate_m * self.mlp(_layer_norm32(x) * (1 + scale_m) + shift_m)


class TrellisLatentFlowTransformer(ModelMixin):
    """
    The flow transformer of the structured-latent stage of TRELLIS, introduced in [Structured 3D Latents for
    Scalable and Versatile 3D Generation](https://huggingface.co/papers/2412.01506).

    It works on a latent carried by the occupied voxels of a grid. Convolution blocks pool the voxels down by
    `patch_size`, a transformer with absolute position embeddings and cross-attention to the condition tokens
    runs on the pooled voxels, and convolution blocks bring the result back to the input voxels, with skip
    connections between the two sides.

    Parameters:
        resolution (`int`, defaults to 64):
            The side of the voxel grid the model was trained on.
        in_channels (`int`, defaults to 8):
            The number of channels of the latent, in.
        out_channels (`int`, defaults to 8):
            The number of channels of the latent, out.
        model_channels (`int`, defaults to 1280):
            The number of channels of the tokens inside the transformer.
        cond_channels (`int`, defaults to 768):
            The number of channels of the condition tokens.
        num_blocks (`int`, defaults to 28):
            The number of transformer blocks.
        num_heads (`int`, defaults to 16):
            The number of attention heads.
        mlp_ratio (`float`, defaults to 4.0):
            The ratio of the width of a block's MLP to `model_channels`.
        patch_size (`int`, defaults to 2):
            How far the voxels are pooled down before the transformer: a power of two.
        num_io_res_blocks (`int`, defaults to 3):
            The number of convolution blocks per level on each side, the pooling one included.
        io_block_channels (`Sequence[int]`, defaults to `(256,)`):
            The number of channels of the convolution blocks, one value per level.
        qk_rms_norm (`bool`, defaults to `True`):
            Whether queries and keys of the self-attention are normalised.
        qk_rms_norm_cross (`bool`, defaults to `False`):
            Whether queries and keys of the cross-attention are normalised.
        torso_dtype (`str`, *optional*):
            The precision the weights were released for, `"float16"` for the released checkpoints. Casting to it
            with [`~ModelMixin.cast`] puts the linear and convolution layers of the blocks in that dtype and
            keeps the input, timestep and output layers in float32.
    """

    _torso = ("input_blocks", "blocks", "out_blocks")
    _torso_layers = (nn.Linear, _SparseConv3d)

    @register_to_config
    def __init__(self, resolution: int = 64, in_channels: int = 8, out_channels: int = 8, model_channels: int = 1280,
                 cond_channels: int = 768, num_blocks: int = 28, num_heads: int = 16, mlp_ratio: float = 4.0, patch_size: int = 2,
                 num_io_res_blocks: int = 3, io_block_channels: Sequence[int] = (256,), qk_rms_norm: bool = True,
                 qk_rms_norm_cross: bool = False, torso_dtype: Optional[str] = None):
        super().__init__()
        levels = list(io_block_channels)
        if 2 ** len(levels) != patch_size:
            raise ValueError("io_block_channels needs one value per halving of patch_size")
        self.resolution, self.in_channels, self.out_channels, self.model_channels = resolution, in_channels, out_channels, model_channels
        self.t_embedder = _TimestepEmbedder(model_channels)
        self.input_layer = nn.Linear(in_channels, levels[0])
        self.input_blocks, self._pools = nn.ModuleList(), []
        for chs, next_chs in zip(levels, levels[1:] + [model_channels]):
            self.input_blocks.extend(_SparseResBlock(chs, model_channels, chs) for _ in range(num_io_res_blocks - 1))
            self.input_blocks.append(_SparseResBlock(chs, model_channels, next_chs))
            self._pools.extend([False] * (num_io_res_blocks - 1) + [True])  # the last block of a level pools first
        self.blocks = nn.ModuleList(_SparseBlock(model_channels, cond_channels, num_heads, mlp_ratio, qk_rms_norm, qk_rms_norm_cross)
                                    for _ in range(num_blocks))
        self.out_blocks = nn.ModuleList()
        for chs, prev_chs in zip(reversed(levels), [model_channels] + list(reversed(levels[1:]))):
            self.out_blocks.append(_SparseResBlock(prev_chs * 2, model_channels, chs))  # unpools first
            self.out_blocks.extend(_SparseResBlock(chs * 2, model_channels, chs) for _ in range(num_io_res_blocks - 1))
        self.out_layer = nn.Linear(levels[0], out_channels)

    def forward(self, hidden_states: SparseTensor, timestep: torch.Tensor,
                encoder_hidden_states: Union[torch.Tensor, SparseTensor], return_dict: bool = True
                ) -> Union[TransformerOutput, Tuple[SparseTensor]]:
        """
        Args:
            hidden_states ([`SparseTensor`]):
                The noisy latent on the occupied voxels, with `in_channels` channels.
            timestep (`torch.Tensor`):
                The timestep in `[0, 1000]`: a scalar, or one value per sample.
            encoder_hidden_states (`torch.Tensor` of shape `(batch_size, sequence_length, cond_channels)` or [`SparseTensor`]):
                The condition tokens. A [`SparseTensor`] with `cond_channels` channels is a condition on voxels:
                every voxel of it is a token of its sample, so samples can have different numbers of tokens.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return a [`TransformerOutput`] instead of a plain tuple.

        Returns:
            [`TransformerOutput`] or `tuple`: The predicted velocity, a [`SparseTensor`] on the voxels of
            `hidden_states` with `out_channels` channels: as `sample`, or as the only element of a tuple.
        """
        dtype, torso = self.input_layer.weight.dtype, self.torso_dtype
        h = hidden_states.replace(self.input_layer(hidden_states.feats.to(dtype)).to(torso))
        timestep = torch.as_tensor(timestep, device=h.device).reshape(-1).expand(h.batch_size)
        temb = self.t_embedder(timestep).to(torso)
        context = encoder_hidden_states.to(torso)
        skips: List[torch.Tensor] = []
        fine: List[Tuple[SparseTensor, torch.Tensor]] = []  # per pooling: the tensor before it and each voxel's coarse row
        for block, pool in zip(self.input_blocks, self._pools):
            if pool:
                before = h
                h, parent = downsample_mean(h)
                fine.append((before, parent))
            h = block(h, temb)
            skips.append(h.feats)
        batch = h.coords[:, 0].long()
        x = h.feats + absolute_position_embedding(h.coords[:, 1:], self.model_channels).to(torso)
        for block in self.blocks:
            x = block(x, batch, temb, context)
        h = h.replace(x)
        per_level = len(self.out_blocks) // len(fine)
        for i, block in enumerate(self.out_blocks):
            feats = torch.cat([h.feats, skips.pop()], 1)
            if i % per_level == 0:  # back onto the voxels the matching input block pooled
                before, parent = fine.pop()
                h, feats = before, feats[parent]
            h = block(h.replace(feats), temb)
        sample = hidden_states.replace(self.out_layer(F.layer_norm(h.feats, h.feats.shape[-1:]).to(dtype)))
        return TransformerOutput(sample) if return_dict else (sample,)
