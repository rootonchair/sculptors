"""Reference sparse ops, written with standard PyTorch tensor ops only.

Neighbour lookup is a ``searchsorted`` over sorted coordinate keys
(``SparseTensor.lookup``); convolution is gather + matmul + ``index_add_`` per
kernel offset, from a cached int32 table of neighbours; attention pads variable-length groups and calls PyTorch SDPA.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

from .backend import dispatch, register_op
from .tensor import SparseTensor


def kernel_offsets(kernel_size: int, device=None) -> torch.Tensor:
    """(k^3, 3) integer offsets in x, y, z order (z fastest), starting at 0."""
    r = torch.arange(kernel_size, device=device)
    return torch.stack(torch.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)


def downsample_coords(coords: torch.Tensor, factor: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Unique coarse coords and, for every fine row, the index of its coarse parent."""
    coarse = coords.clone()
    coarse[:, 1:] = torch.div(coarse[:, 1:], factor, rounding_mode="floor")
    out, inverse = torch.unique(coarse, dim=0, return_inverse=True)
    return out, inverse


def _neighbor_maps(x: SparseTensor, out_coords: torch.Tensor, kernel_size: int, stride: int, padding: int, dilation: int) -> torch.Tensor:
    """(k^3, N_out) int32: for each kernel offset, the input row under every output row, or -1.

    One int32 per pair, not two int64 lists: on the millions of voxels of a decoder's last level the maps of a
    3^3 kernel are otherwise several GB."""
    table = torch.empty(kernel_size ** 3, out_coords.shape[0], dtype=torch.int32, device=out_coords.device)
    for k, off in enumerate(kernel_offsets(kernel_size, out_coords.device)):
        q = out_coords.clone()
        q[:, 1:] = q[:, 1:] * stride + ((off - padding) * dilation).to(q.dtype)
        table[k] = x.lookup(q)
    return table


@register_op("sparse_conv3d")
def _sparse_conv3d_reference(
    x: SparseTensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    kernel_size: int = 3,
    stride: int = 1,
    padding: Optional[int] = None,
    dilation: int = 1,
) -> SparseTensor:
    """Sparse 3D convolution.

    ``weight`` is (k^3, C_in, C_out) with offsets ordered as ``kernel_offsets``.
    ``stride == 1`` is submanifold: outputs live exactly on the input coords.
    ``stride > 1`` outputs on ``unique(coords // stride)`` at ``resolution // stride``.
    """
    if stride == 1:
        padding = kernel_size // 2 if padding is None else padding
        cache_key = ("subm", kernel_size, padding, dilation)
        out_coords, out_res, out_cache = x.coords, x.resolution, x._cache
    else:
        padding = 0 if padding is None else padding
        cache_key = ("strided", kernel_size, stride, padding, dilation)
        if ("down", stride) not in x._cache:
            x._cache[("down", stride)] = downsample_coords(x.coords, stride)
        out_coords = x._cache[("down", stride)][0]
        out_res, out_cache = -(-x.resolution // stride), None
    if cache_key not in x._cache:
        x._cache[cache_key] = _neighbor_maps(x, out_coords, kernel_size, stride, padding, dilation)
    out = x.feats.new_zeros(out_coords.shape[0], weight.shape[-1])
    for idx, w in zip(x._cache[cache_key], weight):
        rows = (idx >= 0).nonzero().squeeze(1)
        if rows.numel():
            out.index_add_(0, rows, (x.feats[idx[rows].long()] @ w).to(out.dtype))  # autocast makes the product half
    if bias is not None:
        out = out + bias
    return SparseTensor(out_coords, out, out_res, x.batch_size, out_cache)


@register_op("sparse_downsample")
def _sparse_downsample_reference(x: SparseTensor, factor: int = 2, reduce: str = "mean") -> SparseTensor:
    """Pool every ``factor``^3 block onto its coarse voxel."""
    if ("down", factor) not in x._cache:
        x._cache[("down", factor)] = downsample_coords(x.coords, factor)
    coords, inverse = x._cache[("down", factor)]
    out = x.feats.new_zeros(coords.shape[0], x.feats.shape[1])
    if reduce == "mean":
        counts = torch.bincount(inverse, minlength=coords.shape[0]).clamp(min=1)
        out = out.index_add_(0, inverse, x.feats) / counts[:, None].to(x.dtype)
    elif reduce == "max":
        out.scatter_reduce_(0, inverse[:, None].expand_as(x.feats), x.feats, reduce="amax", include_self=False)
    else:
        raise ValueError(reduce)
    return SparseTensor(coords, out, -(-x.resolution // factor), x.batch_size)


@register_op("sparse_subdivide")
def _sparse_subdivide_reference(
    x: SparseTensor, factor: int = 2, reference: Optional[torch.Tensor] = None, mode: str = "repeat"
) -> SparseTensor:
    """Split every voxel into ``factor``^3 children at ``resolution * factor``.

    ``mode="repeat"`` copies the parent features; ``mode="shuffle"`` reads child
    ``j`` from channel slice ``j`` of the parent (C must divide by factor^3).
    ``reference`` (M, 4) fine coords keeps only the children listed there
    (reference-guided subdivision, used by decoders that prune as they upsample).
    """
    offs = kernel_offsets(factor, x.device).to(torch.int32)
    k = offs.shape[0]
    coords = x.coords[:, None, :].repeat(1, k, 1)
    coords[:, :, 1:] = coords[:, :, 1:] * factor + offs[None]
    if mode == "repeat":
        feats = x.feats[:, None, :].expand(-1, k, -1)
    elif mode == "shuffle":
        feats = x.feats.reshape(len(x), k, -1)
    else:
        raise ValueError(mode)
    coords, feats = coords.reshape(-1, 4), feats.reshape(len(x) * k, -1)
    out = SparseTensor(coords, feats, x.resolution * factor, x.batch_size)
    if reference is not None:
        ref = SparseTensor(reference, reference.new_zeros(reference.shape[0], 0, dtype=x.dtype), out.resolution, x.batch_size)
        keep = ref.lookup(coords) >= 0
        out = SparseTensor(coords[keep], feats[keep], out.resolution, x.batch_size)
    return out


# -- attention ---------------------------------------------------------------
def pad_groups(feats: torch.Tensor, group: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack rows into (G, L_max, C) by integer ``group`` id.

    Returns the padded tensor, a (G, L_max) validity mask and, for every input
    row, its flat position in the padded tensor (``padded.flatten(0, 1)[pos] == feats``).
    """
    uniq, inv, counts = torch.unique(group, return_inverse=True, return_counts=True)
    order = torch.argsort(inv, stable=True)
    starts = torch.cumsum(counts, 0) - counts
    rank = torch.empty_like(order)
    rank[order] = torch.arange(order.numel(), device=order.device) - starts[inv[order]]
    lmax = int(counts.max().item())
    pos = inv * lmax + rank
    padded = feats.new_zeros(uniq.numel() * lmax, feats.shape[1])
    padded[pos] = feats
    mask = torch.zeros(uniq.numel() * lmax, dtype=torch.bool, device=feats.device)
    mask[pos] = True
    return padded.view(uniq.numel(), lmax, -1), mask.view(uniq.numel(), lmax), pos


def morton_code(xyz: torch.Tensor, bits: int = 12) -> torch.Tensor:
    """Z-order key of integer (N, 3) coords."""
    xyz = xyz.long()
    code = torch.zeros(xyz.shape[0], dtype=torch.long, device=xyz.device)
    for b in range(bits):
        for a in range(3):
            code |= ((xyz[:, a] >> b) & 1) << (3 * b + (2 - a))
    return code


def attention_groups(
    x: SparseTensor, mode: str = "full", window_size: int = 8, shift: int = 0, patch_size: int = 1024
) -> torch.Tensor:
    """Group id per voxel: voxels attend only within their group.

    ``full``: one group per batch item. ``windowed``: cubic windows of
    ``window_size`` voxels, offset by ``shift``. ``serialized``: consecutive runs
    of ``patch_size`` voxels along the Z-order curve.
    """
    b = x.coords[:, 0].long()
    if mode == "full":
        return b
    if mode == "windowed":
        w = torch.div(x.coords[:, 1:].long() + shift, window_size, rounding_mode="floor")
        n = (x.resolution + shift) // window_size + 1
        return ((b * n + w[:, 0]) * n + w[:, 1]) * n + w[:, 2]
    if mode == "serialized":
        key = (b << 40) | morton_code(x.coords[:, 1:])
        order = torch.argsort(key)
        counts = x.batch_counts()
        starts = torch.cumsum(counts, 0) - counts
        rank = torch.empty_like(order)
        rank[order] = torch.arange(order.numel(), device=order.device) - starts[b[order]]
        npatch = int(-(-int(counts.max().item()) // patch_size))
        return b * npatch + torch.div(rank, patch_size, rounding_mode="floor")
    raise ValueError(f"unknown attention mode {mode!r}")


@register_op("sparse_attention")
def _sparse_attention_reference(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, group: torch.Tensor, num_heads: int
) -> torch.Tensor:
    """Self-attention of (N, C) rows restricted to rows that share a ``group`` id."""
    n, c = q.shape
    qkv, mask, pos = pad_groups(torch.cat([q, k, v], 1), group)
    g, l, _ = qkv.shape
    qp, kp, vp = (t.reshape(g, l, num_heads, c // num_heads).transpose(1, 2) for t in qkv.split(c, dim=-1))
    # Bound the (groups, heads, L, L) attention matrix to about 2^27 entries per call.
    step = max(1, (1 << 27) // (num_heads * l * l))
    out = torch.cat([
        F.scaled_dot_product_attention(qp[i : i + step], kp[i : i + step], vp[i : i + step], attn_mask=mask[i : i + step, None, None, :])
        for i in range(0, g, step)
    ])
    return out.transpose(1, 2).reshape(g * l, c)[pos]


@register_op("sparse_cross_attention")
def _sparse_cross_attention_reference(
    q: torch.Tensor, batch: torch.Tensor, k: torch.Tensor, v: torch.Tensor, num_heads: int,
    kv_batch: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Each (N, C) row attends to the context of its own batch item.

    The context is dense, keys and values (B, L, C), or ragged: (M, C) rows with the batch item ``kv_batch`` (M,)
    of each, as the voxels of a sparse condition. Every batch item with queries needs at least one context row."""
    c = q.shape[1]
    qp, _, pos = pad_groups(q, batch)
    present = torch.unique(batch)  # batch items that have voxels, in pad order
    g, l, _ = qp.shape
    heads = lambda t: t.reshape(t.shape[0], t.shape[1], num_heads, c // num_heads).transpose(1, 2)
    if kv_batch is None:
        out = F.scaled_dot_product_attention(heads(qp), heads(k[present]), heads(v[present]))
    else:
        kvp, kv_mask, _ = pad_groups(torch.cat([k, v], 1), kv_batch)
        kv_items = torch.unique(kv_batch)
        rows = torch.searchsorted(kv_items, present).clamp_(max=kv_items.numel() - 1)
        if not torch.equal(kv_items[rows], present):
            raise ValueError("every batch item with queries needs context rows")
        kvp, kv_mask = kvp[rows], kv_mask[rows]
        out = F.scaled_dot_product_attention(heads(qp), heads(kvp[..., :c]), heads(kvp[..., c:]),
                                             attn_mask=kv_mask[:, None, None, :])
    return out.transpose(1, 2).reshape(g * l, c)[pos]


def sample_sparse_field(x: SparseTensor, points: torch.Tensor, batch_index: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
    """Trilinear lookup of voxel features at continuous ``points`` in voxel units.

    Voxel ``(i, j, k)`` covers ``[i, i+1)``; its feature sits at the centre.
    Weights of inactive corners are dropped and the rest renormalised.
    Returns (M, C) features and an (M,) mask of points with at least one active corner.
    """
    g = points - 0.5
    base = torch.floor(g)
    frac = g - base
    out = points.new_zeros(points.shape[0], x.feats.shape[1])
    wsum = points.new_zeros(points.shape[0])
    for off in kernel_offsets(2, points.device):
        w = torch.where(off.bool(), frac, 1 - frac).prod(-1)
        q = torch.cat([torch.full_like(base[:, :1], batch_index), base + off], 1)
        idx = x.lookup(q)
        ok = idx >= 0
        out[ok] += w[ok, None] * x.feats[idx[ok]].to(out.dtype)
        wsum[ok] += w[ok]
    hit = wsum > 1e-8
    out[hit] /= wsum[hit, None]
    return out, hit


sparse_conv3d = dispatch("sparse_conv3d")
sparse_downsample = dispatch("sparse_downsample")
sparse_subdivide = dispatch("sparse_subdivide")
sparse_attention = dispatch("sparse_attention")
sparse_cross_attention = dispatch("sparse_cross_attention")
