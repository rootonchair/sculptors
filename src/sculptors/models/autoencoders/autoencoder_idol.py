"""IDOL decoders: a latent to anchor points (an octree of occupancy probabilities), and anchors to 3D Gaussians.

Port of ``OctreeProbabilityFixedlenDecoder`` and ``GaussianFixedlenDecoder`` from
https://github.com/speridlabs/idol-sdk (Apache-2.0). Parameter names match the released ``decoder.safetensors``
and ``decoder_gs.safetensors``. As in the original, the linear layers of the blocks run in float16 and the rest
in float32.

The octree decoder predicts, for each occupied cell of a level, how the cell's points split among its eight
children; [`IdolOctreeDecoder.sample`] walks it from the root to `level`, dividing a fixed number of anchor
points by systematic resampling, then jitters each anchor inside its leaf cell. The Gaussian decoder turns each
anchor into `num_gaussians` Gaussians around it.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...configuration_utils import register_to_config
from ..modeling_outputs import DecoderOutput
from ..modeling_utils import ModelMixin
from ..transformers.transformer_idol import _attention, _FeedForward, _LayerNorm32, _MultiHeadRMSNorm, _SinusoidalEmbedder


def _point_embedding_v2(x: torch.Tensor, channels: int, max_res: int = 10) -> torch.Tensor:
    """The original's ``PcdAbsolutePositionEmbedderv2``: `x` `(N, C)` -> sines then cosines of `channels // C // 2`
    frequencies `2 ** linspace(0, max_res)` times pi per coordinate, zero-padded to `channels`."""
    n, c = x.shape
    freqs = torch.pow(2.0, torch.linspace(0.0, float(max_res), steps=channels // c // 2, dtype=torch.float32))
    ang = x.unsqueeze(-1) * freqs.to(x.device, x.dtype) * torch.pi
    embed = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1).reshape(n, -1)
    if embed.shape[1] < channels:
        embed = torch.cat([embed, torch.zeros(n, channels - embed.shape[1], device=embed.device, dtype=embed.dtype)], dim=-1)
    return embed


class _MultiHeadAttention(nn.Module):
    def __init__(self, channels: int, num_heads: int, ctx_channels: Optional[int] = None, cross: bool = False):
        super().__init__()
        self.num_heads, self.cross = num_heads, cross
        head_dim = channels // num_heads
        if cross:
            self.to_q = nn.Linear(channels, channels)
            self.to_kv = nn.Linear(ctx_channels, channels * 2)
        else:
            self.to_qkv = nn.Linear(channels, channels * 3)
        self.q_rms_norm = _MultiHeadRMSNorm(head_dim, num_heads)
        self.k_rms_norm = _MultiHeadRMSNorm(head_dim, num_heads)
        self.to_out = nn.Linear(channels, channels)

    def forward(self, x: torch.Tensor, context: Optional[torch.Tensor] = None) -> torch.Tensor:
        b, n, _ = x.shape
        if self.cross:
            q = self.q_rms_norm(self.to_q(x).reshape(b, n, self.num_heads, -1))
            k, v = self.to_kv(context).reshape(b, context.shape[1], 2, self.num_heads, -1).unbind(dim=2)
            h = _attention(q, self.k_rms_norm(k), v)
        else:
            q, k, v = self.to_qkv(x).reshape(b, n, 3, self.num_heads, -1).unbind(dim=2)
            h = _attention(self.q_rms_norm(q), self.k_rms_norm(k), v)
        return self.to_out(h.reshape(b, n, -1))


class _CrossBlock(nn.Module):
    """Self-attention, cross-attention to the latent, MLP."""

    def __init__(self, channels: int, ctx_channels: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = _LayerNorm32(channels, elementwise_affine=False, eps=1e-6)
        self.norm2 = _LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.norm3 = _LayerNorm32(channels, elementwise_affine=False, eps=1e-6)
        self.self_attn = _MultiHeadAttention(channels, num_heads)
        self.cross_attn = _MultiHeadAttention(channels, num_heads, ctx_channels=ctx_channels, cross=True)
        self.mlp = _FeedForward(channels, mlp_ratio)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.norm1(x))
        x = x + self.cross_attn(self.norm2(x), context)
        return x + self.mlp(self.norm3(x))


class _ModulatedCrossOnlyBlock(nn.Module):
    """Cross-attention to the latent and MLP, modulated by the octree level."""

    def __init__(self, channels: int, ctx_channels: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = _LayerNorm32(channels, elementwise_affine=False, eps=1e-6)
        self.norm2 = _LayerNorm32(channels, elementwise_affine=False, eps=1e-6)
        self.cross_attn = _MultiHeadAttention(channels, num_heads, ctx_channels=ctx_channels, cross=True)
        self.mlp = _FeedForward(channels, mlp_ratio)

    def forward(self, x: torch.Tensor, mod: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.chunk(6, dim=1)
        h = self.norm1(x) * (1 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
        x = x + self.cross_attn(h, context) * gate_msa.unsqueeze(1)
        h = self.norm2(x) * (1 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
        return x + self.mlp(h) * gate_mlp.unsqueeze(1)


def _rand(shape, generator: Optional[torch.Generator], device) -> torch.Tensor:
    gen_device = generator.device if generator is not None else device
    return torch.rand(shape, generator=generator, device=gen_device, dtype=torch.float32).to(device)


def systematic_sample(probs: torch.Tensor, counts: torch.Tensor, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """
    Split `counts[i]` points among the `P` outcomes of row `i` of `probs` by systematic resampling: one uniform
    offset per row, then `counts[i]` evenly spaced draws. Rows with the same count are drawn together, as in the
    original, so a generator gives the original's draws.

    Args:
        probs (`torch.Tensor` of shape `(..., P)`):
            Non-negative weights; a row of zeros counts as uniform.
        counts (`torch.Tensor` of shape `(...)`):
            The points of each row.
        generator (`torch.Generator`, *optional*):
            The source of the offsets.

    Returns:
        `torch.Tensor` of shape `(..., P)`, int64: the points per outcome, summing to `counts` over the last axis.
    """
    batch_shape, num = counts.shape, probs.size(-1)
    device = probs.device
    probs = probs.reshape(-1, num).to(torch.float32).clamp_min(0)
    counts = counts.reshape(-1).to(device=device, dtype=torch.long)
    row_sums = probs.sum(1, keepdim=True)
    zero = row_sums.eq(0)
    probs = probs / row_sums.clamp_min(1)
    if zero.any():
        probs = probs.clone()
        probs[zero.expand_as(probs)] = 1.0 / num
    out = torch.zeros(counts.numel(), num, dtype=torch.long, device=device)
    cdf = probs.cumsum(dim=1).clamp(max=1.0 - 1e-12)
    unique, inverse = counts.unique(sorted=False, return_inverse=True)
    for index, n in enumerate(unique.tolist()):
        if n == 0:
            continue
        rows = (inverse == index).nonzero(as_tuple=False).squeeze(1)
        u0 = _rand((rows.numel(), 1), generator, device) / float(n)
        grid = torch.arange(n, device=device, dtype=torch.float32)[None, :] / float(n)
        idx = torch.searchsorted(cdf.index_select(0, rows), (u0 + grid).clamp(max=1.0 - 1e-12)).clamp_max(num - 1)
        buf = torch.zeros(rows.numel(), num, dtype=torch.float32, device=device)
        buf.scatter_add_(1, idx, torch.ones_like(idx, dtype=buf.dtype))
        out.index_copy_(0, rows, buf.to(torch.long))
    return out.view(*batch_shape, num)


class IdolOctreeDecoder(ModelMixin):
    """
    The octree decoder of IDOL: for the cells of one octree level, the probabilities of their eight children,
    conditioned on the latent by cross-attention.

    Args:
        model_channels (`int`, *optional*, defaults to 1024):
            The width of the decoder.
        cond_channels (`int`, *optional*, defaults to 16):
            The channels of a latent token.
        num_blocks (`int`, *optional*, defaults to 4):
            The cross-attention blocks.
        num_heads (`int`, *optional*, defaults to 16):
            The attention heads.
        mlp_ratio (`float`, *optional*, defaults to 4.0):
            The hidden width of the MLPs over `model_channels`.
        torso_dtype (`str`, *optional*):
            The dtype the blocks' linear layers run in, applied by `from_pretrained(dtype="auto")`.
    """

    _torso = ("blocks",)

    @register_to_config
    def __init__(self, model_channels: int = 1024, cond_channels: int = 16, num_blocks: int = 4, num_heads: int = 16,
                 mlp_ratio: float = 4.0, torso_dtype: Optional[str] = None):
        super().__init__()
        self.in_proj = nn.Linear(3, model_channels)
        self.input_layer = nn.Linear(model_channels, model_channels)
        self.l_embedder = _SinusoidalEmbedder(model_channels, max_period=1024, two_pi=True)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(model_channels, 6 * model_channels))
        self.blocks = nn.ModuleList([_ModulatedCrossOnlyBlock(model_channels, cond_channels, num_heads, mlp_ratio)
                                     for _ in range(num_blocks)])
        self.out_proj = nn.Linear(model_channels, 8)

    def forward(self, points: torch.Tensor, level: torch.Tensor, latents: torch.Tensor,
                return_dict: bool = True) -> Union[DecoderOutput, Tuple[torch.Tensor]]:
        """
        The children's logits of octree cells.

        Args:
            points (`torch.Tensor` of shape `(batch_size, num_cells, 3)`):
                The cell centres, in `[0, 1]`.
            level (`torch.Tensor` of shape `(batch_size,)`):
                The resolution of the children's level, `2 ** level`.
            latents (`torch.Tensor` of shape `(batch_size, num_tokens, cond_channels)`):
                The latent.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return a [`DecoderOutput`] or a tuple.

        Returns:
            [`DecoderOutput`] or `tuple`: `sample` of shape `(batch_size, num_cells, 8)`, one logit per child, x
            fastest, then y, then z.
        """
        b, n, _ = points.shape
        half = self.torso_dtype
        h = self.in_proj(points) + _point_embedding_v2(points.view(-1, 3), self.config["model_channels"]).view(b, n, -1)
        h = self.input_layer(h)
        mod = self.adaLN_modulation(self.l_embedder(level.type(h.dtype))).type(half)
        out, context = h.type(half), latents.type(half)
        for block in self.blocks:
            out = block(out, mod, context)
        out = out.type(h.dtype).type(latents.dtype)
        out = self.out_proj(F.layer_norm(out, out.shape[-1:]))
        return DecoderOutput(sample=out) if return_dict else (out,)

    @torch.no_grad()
    def sample(self, latents: torch.Tensor, num_points: int, level: int = 8, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        """
        Place `num_points` anchor points: from the root, the points of each occupied cell are divided among its
        children by systematic resampling of the predicted probabilities, down to `level`; each point is then
        placed uniformly at random in its leaf cell.

        Args:
            latents (`torch.Tensor` of shape `(batch_size, num_tokens, cond_channels)`):
                The latent, in float32.
            num_points (`int`):
                The anchors per shape.
            level (`int`, *optional*, defaults to 8):
                The depth of the octree: leaves of side `2 ** -level`.
            generator (`torch.Generator`, *optional*):
                The source of the resampling offsets and of the jitter.

        Returns:
            `torch.Tensor` of shape `(batch_size, num_points, 3)`: the anchors in `[0, 1]^3`.
        """
        b, device = latents.shape[0], latents.device
        child_offset = torch.tensor([[i, j, k] for k in (0, 1) for j in (0, 1) for i in (0, 1)], dtype=torch.long, device=device)
        coords = torch.zeros(b, 1, 3, dtype=torch.long, device=device)
        counts = torch.full((b, 1), num_points, dtype=torch.long, device=device)
        batch_index = torch.arange(b, device=device).unsqueeze(1)
        for depth in range(1, level + 1):
            parent = (coords.to(torch.float32) + 0.5) / (1 << (depth - 1))
            resolution = torch.full((b,), 1 << depth, dtype=torch.long, device=device)
            probs = torch.softmax(self(parent, resolution, latents, return_dict=False)[0], dim=-1)
            split = systematic_sample(probs, counts, generator).flatten(1, 2)
            children = (coords[:, :, None, :] * 2 + child_offset[None, None]).flatten(1, 2)
            mask = split > 0
            width = int(mask.sum(dim=1).max().item())
            slot = (mask.cumsum(dim=1) - 1)[mask]
            rows = batch_index.expand_as(mask)[mask]
            coords = torch.zeros(b, width, 3, dtype=children.dtype, device=device)
            coords[rows, slot] = children[mask]
            counts = torch.zeros(b, width, dtype=split.dtype, device=device)
            counts[rows, slot] = split[mask]
        leaves = torch.repeat_interleave(coords.flatten(0, 1), counts.flatten(0, 1), dim=0).reshape(b, num_points, -1)
        return (leaves.to(torch.float32) + _rand(leaves.shape, generator, device)) / (1 << level)


def _inverse_sigmoid(x: torch.Tensor) -> torch.Tensor:
    return torch.log(x / (1 - x))


def _inverse_softplus(x: torch.Tensor) -> torch.Tensor:
    return x + torch.log(-torch.expm1(-x))


class IdolGaussianDecoder(ModelMixin):
    """
    The Gaussian decoder of IDOL: each anchor point becomes `num_gaussians` Gaussians, from self-attention among
    the anchors and cross-attention to the latent.

    Args:
        in_channels (`int`, *optional*, defaults to 3):
            The channels of an anchor (its position).
        model_channels (`int`, *optional*, defaults to 1024):
            The width of the decoder.
        cond_channels (`int`, *optional*, defaults to 16):
            The channels of a latent token.
        num_blocks (`int`, *optional*, defaults to 16):
            The blocks.
        num_heads (`int`, *optional*, defaults to 16):
            The attention heads.
        representation_config (`Dict`, *optional*):
            The original's Gaussian settings: `num_gaussians` per anchor, a learning-rate factor per attribute
            (`lr`, applied to the raw outputs), `perturbe_size` (the reach of the offsets), `scaling_bias`,
            `opacity_bias` and `3d_filter_kernel_size` (the smallest scale).
        mlp_ratio (`float`, *optional*, defaults to 4.0):
            The hidden width of the MLPs over `model_channels`.
        torso_dtype (`str`, *optional*):
            The dtype the blocks' linear layers run in, applied by `from_pretrained(dtype="auto")`.
    """

    _torso = ("blocks",)
    _layout = {"_xyz": (3,), "_features_dc": (1, 3), "_scaling": (3,), "_rotation": (4,), "_opacity": (1,), "_offset_scale": (1,)}

    @register_to_config
    def __init__(self, in_channels: int = 3, model_channels: int = 1024, cond_channels: int = 16, num_blocks: int = 16,
                 num_heads: int = 16, representation_config: Optional[Dict] = None, mlp_ratio: float = 4.0,
                 torso_dtype: Optional[str] = None):
        super().__init__()
        rep = representation_config or {
            "num_gaussians": 32, "lr": {"_xyz": 1.0, "_features_dc": 1.0, "_opacity": 1.0, "_scaling": 1.0, "_rotation": 0.1},
            "perturbe_size": 1.5, "3d_filter_kernel_size": 0.0009, "scaling_bias": 0.004, "opacity_bias": 0.1}
        self.rep = rep
        per_anchor, start, self.ranges = rep["num_gaussians"], 0, {}
        for name, shape in self._layout.items():
            size = per_anchor * math.prod(shape)
            self.ranges[name] = (start, start + size)
            start += size
        self.in_proj = nn.Linear(in_channels, model_channels)
        self.input_layer = nn.Linear(model_channels, model_channels)
        self.blocks = nn.ModuleList([_CrossBlock(model_channels, cond_channels, num_heads, mlp_ratio) for _ in range(num_blocks)])
        self.out_proj = nn.Linear(model_channels, start)
        self.register_buffer("points_offset_perturbation", torch.zeros(per_anchor, 3))
        self.register_buffer("base_offset_scale", torch.zeros(()))

    def forward(self, points: torch.Tensor, latents: torch.Tensor, return_dict: bool = True) -> Union[DecoderOutput, Tuple[torch.Tensor]]:
        """
        The raw Gaussian parameters of each anchor.

        Args:
            points (`torch.Tensor` of shape `(batch_size, num_anchors, 3)`):
                The anchors, in `[0, 1]`.
            latents (`torch.Tensor` of shape `(batch_size, num_tokens, cond_channels)`):
                The latent.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return a [`DecoderOutput`] or a tuple.

        Returns:
            [`DecoderOutput`] or `tuple`: `sample` of shape `(batch_size, num_anchors, 15 * num_gaussians)`, the raw
            parameters, attribute by attribute (offsets, colours, scales, rotations, opacities, offset scales).
        """
        b, n, c = points.shape
        half = self.torso_dtype
        h = self.in_proj(points) + _point_embedding_v2(points.view(-1, c), self.config["model_channels"]).view(b, n, -1)
        h = self.input_layer(h)
        out, context = h.type(half), latents.type(half)
        for block in self.blocks:
            out = block(out, context)
        out = out.type(h.dtype).type(latents.dtype)
        out = self.out_proj(F.layer_norm(out, out.shape[-1:]))
        return DecoderOutput(sample=out) if return_dict else (out,)

    def _slice(self, features: torch.Tensor, name: str) -> torch.Tensor:
        start, end = self.ranges[name]
        return features[:, :, start:end].reshape(features.shape[0], -1, self.rep["num_gaussians"], *self._layout[name])

    def to_gaussians(self, points: torch.Tensor, features: torch.Tensor) -> List[Dict[str, torch.Tensor]]:
        """
        Activate the raw parameters, as the original's ``to_representation`` and ``Gaussian``.

        Args:
            points (`torch.Tensor` of shape `(batch_size, num_anchors, 3)`):
                The anchors.
            features (`torch.Tensor`):
                The raw parameters [`~IdolGaussianDecoder.forward`] returned for them.

        Returns:
            `List[Dict[str, torch.Tensor]]`: Per shape, `xyz` `(N, 3)` in the original's frame (z up, inside
            `[-0.5, 0.5]^3`), `features_dc` `(N, 3)`, `scaling` `(N, 3)`, `rotation` `(N, 4)` and `opacity` `(N,)`.
        """
        rep, lr = self.rep, self.rep["lr"]
        offset_scale = F.softplus(self._slice(features, "_offset_scale") + self.base_offset_scale)
        offset = self._slice(features, "_xyz") * lr["_xyz"] + self.points_offset_perturbation
        offset = torch.tanh(offset) * 0.5 * rep["perturbe_size"] * offset_scale
        device = features.device
        scaling_offset = _inverse_softplus(torch.tensor(rep["scaling_bias"])).to(device)
        opacity_offset = _inverse_sigmoid(torch.tensor(rep["opacity_bias"])).to(device)
        identity = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device)
        results = []
        for i in range(features.shape[0]):
            raw = {name: self._slice(features[i:i + 1], name)[0].flatten(0, 1) * lr[name]
                   for name in ("_features_dc", "_scaling", "_rotation", "_opacity")}
            xyz = (offset[i] + points[i, :, None, :]).flatten(0, 1)
            scaling = F.softplus(raw["_scaling"] + scaling_offset)
            results.append({
                "xyz": xyz * 1.0 - 0.5,  # the original's box: origin -0.5, side 1
                "features_dc": raw["_features_dc"].reshape(-1, 3),
                "scaling": torch.sqrt(torch.square(scaling) + rep["3d_filter_kernel_size"] ** 2),
                "rotation": F.normalize(raw["_rotation"] + identity[None, :]),
                "opacity": torch.sigmoid(raw["_opacity"] + opacity_offset).reshape(-1),
            })
        return results
