"""Tile-based triangle rasterizer in pure PyTorch (the reference for texture baking).

Triangles are binned into screen tiles by bounding box; each tile evaluates the
edge functions of its triangles on its pixels and keeps the nearest hit.
"""

from __future__ import annotations

from typing import Tuple

import torch


def rasterize(
    pos: torch.Tensor, faces: torch.Tensor, height: int, width: int, tile: int = 32, max_pairs: int = 1 << 22
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rasterize triangles.

    ``pos`` is (V, 3) NDC (x, y in [-1, 1], smaller z is nearer) or (V, 4) clip
    space, in which case barycentrics are perspective-correct. Pixel row 0 is
    y = -1 and column 0 is x = -1.

    Returns ``face_idx`` (H, W) long with -1 for background, ``bary`` (H, W, 3)
    and ``depth`` (H, W) (inf for background).
    """
    device = pos.device
    if pos.shape[1] == 4:
        w = pos[:, 3:].clamp(min=1e-8)
        ndc, inv_w = pos[:, :3] / w, 1.0 / w[:, 0]
    else:
        ndc, inv_w = pos, None
    # Pixel-space vertex positions; pixel (r, c) has its centre at (c + 0.5, r + 0.5).
    px = torch.stack([(ndc[:, 0] + 1) * 0.5 * width, (ndc[:, 1] + 1) * 0.5 * height], -1)
    tri = px[faces]  # (F, 3, 2)
    z = ndc[:, 2][faces]  # (F, 3)

    face_idx = torch.full((height, width), -1, dtype=torch.long, device=device)
    bary = torch.zeros(height, width, 3, device=device)
    depth = torch.full((height, width), float("inf"), device=device)
    if faces.shape[0] == 0:
        return face_idx, bary, depth

    # Bin triangles into tiles.
    nty, ntx = -(-height // tile), -(-width // tile)
    lo = torch.floor(tri.min(1).values / tile).long()
    hi = torch.floor(tri.max(1).values / tile).long()
    lo[:, 0], hi[:, 0] = lo[:, 0].clamp(0, ntx - 1), hi[:, 0].clamp(0, ntx - 1)
    lo[:, 1], hi[:, 1] = lo[:, 1].clamp(0, nty - 1), hi[:, 1].clamp(0, nty - 1)
    onscreen = (tri.max(1).values >= 0).all(1) & (tri.min(1).values[:, 0] <= width) & (tri.min(1).values[:, 1] <= height)
    span = (hi - lo + 1) * onscreen[:, None]
    count = span[:, 0] * span[:, 1]
    fid = torch.repeat_interleave(torch.arange(faces.shape[0], device=device), count)
    local = torch.arange(fid.numel(), device=device) - torch.repeat_interleave(torch.cumsum(count, 0) - count, count)
    tx = lo[fid, 0] + local % span[fid, 0]
    ty = lo[fid, 1] + local // span[fid, 0]
    tile_id = ty * ntx + tx
    order = torch.argsort(tile_id, stable=True)
    fid, tile_id = fid[order], tile_id[order]
    tiles, starts = torch.unique_consecutive(tile_id, return_counts=True)
    ends = torch.cumsum(starts, 0)

    ys, xs = torch.meshgrid(torch.arange(tile, device=device), torch.arange(tile, device=device), indexing="ij")
    chunk = max(1, max_pairs // (tile * tile))
    for t, end, n in zip(tiles.tolist(), ends.tolist(), starts.tolist()):
        y0, x0 = (t // ntx) * tile, (t % ntx) * tile
        h, w_ = min(tile, height - y0), min(tile, width - x0)
        p = torch.stack([xs[:h, :w_] + x0 + 0.5, ys[:h, :w_] + y0 + 0.5], -1).reshape(-1, 2).float()  # (P, 2)
        best_d = torch.full((p.shape[0],), float("inf"), device=device)
        best_f = torch.full((p.shape[0],), -1, dtype=torch.long, device=device)
        best_b = torch.zeros(p.shape[0], 3, device=device)
        for s in range(end - n, end, chunk):
            f = fid[s : min(s + chunk, end)]
            a, b, c = tri[f, 0][:, None], tri[f, 1][:, None], tri[f, 2][:, None]  # (n, 1, 2)
            q = p[None]
            edge = lambda u, v: (v[..., 0] - u[..., 0]) * (q[..., 1] - u[..., 1]) - (v[..., 1] - u[..., 1]) * (q[..., 0] - u[..., 0])
            w0, w1, w2 = edge(b, c), edge(c, a), edge(a, b)  # (n, P)
            area = w0 + w1 + w2
            inside = ((w0 >= 0) & (w1 >= 0) & (w2 >= 0) | (w0 <= 0) & (w1 <= 0) & (w2 <= 0)) & (area.abs() > 1e-12)
            bc = torch.stack([w0, w1, w2], -1) / torch.where(area.abs() > 1e-12, area, torch.ones_like(area))[..., None]
            d = (bc * z[f][:, None, :]).sum(-1).masked_fill(~inside, float("inf"))
            dmin, arg = d.min(0)
            better = dmin < best_d
            cols = torch.arange(p.shape[0], device=device)
            best_d = torch.where(better, dmin, best_d)
            best_f = torch.where(better, f[arg], best_f)
            best_b = torch.where(better[:, None], bc[arg, cols], best_b)
        face_idx[y0 : y0 + h, x0 : x0 + w_] = best_f.view(h, w_)
        depth[y0 : y0 + h, x0 : x0 + w_] = best_d.view(h, w_)
        bary[y0 : y0 + h, x0 : x0 + w_] = best_b.view(h, w_, 3)

    if inv_w is not None:  # perspective-correct barycentrics
        hit = face_idx >= 0
        bw = bary[hit] * inv_w[faces[face_idx[hit]]]
        bary[hit] = bw / bw.sum(-1, keepdim=True)
    return face_idx, bary, depth


def interpolate(attr: torch.Tensor, faces: torch.Tensor, face_idx: torch.Tensor, bary: torch.Tensor) -> torch.Tensor:
    """Per-pixel (H, W, C) interpolation of per-vertex ``attr`` (V, C); background pixels are 0."""
    hit = face_idx >= 0
    out = attr.new_zeros(*face_idx.shape, attr.shape[1])
    out[hit] = (attr[faces[face_idx[hit]]] * bary[hit][..., None]).sum(1)
    return out
