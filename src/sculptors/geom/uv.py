"""UV unwrapping: xatlas, axis-aligned projection charts, or a per-triangle atlas."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch

from ..utils.mesh import Mesh


def _unwrap_xatlas(mesh: Mesh) -> Mesh:
    import xatlas

    v = mesh.vertices.cpu().numpy().astype(np.float32)
    f = mesh.faces.cpu().numpy().astype(np.uint32)
    vmapping, indices, uvs = xatlas.parametrize(v, f)
    index = torch.as_tensor(vmapping.astype(np.int64))
    out = mesh.to("cpu").select_vertices(index, torch.as_tensor(indices.astype(np.int64)))
    out.uvs = torch.as_tensor(uvs, dtype=torch.float32)
    return out


def _unwrap_per_triangle(mesh: Mesh, margin: float = 0.08) -> Mesh:
    """Every triangle gets its own half of a grid cell: overlap-free, but with a seam on every edge."""
    nf = mesh.num_faces
    n = max(1, math.ceil(math.sqrt(nf / 2)))
    fi = torch.arange(nf)
    cell, upper = fi // 2, (fi % 2).bool()
    origin = torch.stack([cell % n, cell // n], -1).float()
    m = margin
    lower_tri = torch.tensor([[m, m], [1 - 2 * m, m], [m, 1 - 2 * m]])
    upper_tri = torch.tensor([[1 - m, 1 - m], [2 * m, 1 - m], [1 - m, 2 * m]])
    local = torch.where(upper[:, None, None], upper_tri[None], lower_tri[None])
    uvs = ((origin[:, None, :] + local) / n).reshape(-1, 2)
    out = mesh.to("cpu").select_vertices(mesh.faces.cpu().reshape(-1), torch.arange(nf * 3).reshape(-1, 3))
    out.uvs = uvs
    return out


def _face_pairs(faces: torch.Tensor, num_vertices: int) -> torch.Tensor:
    """(P, 2) faces on either side of an edge that exactly two faces share.

    An edge with more faces is where separate sheets touch; a chart that crossed it would hold two surfaces
    lying on top of each other in the projection."""
    f = faces.long()
    e = torch.cat([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    key, order = (e.min(1).values * num_vertices + e.max(1).values).sort()
    _, inverse, counts = torch.unique_consecutive(key, return_inverse=True, return_counts=True)
    first = ((counts[inverse] == 2)[:-1] & (key[1:] == key[:-1])).nonzero().squeeze(1)
    face = order % f.shape[0]
    return torch.stack([face[first], face[first + 1]], 1)


def _pack_shelves(w: np.ndarray, h: np.ndarray, pad_ratio: float):
    """Place rectangles on shelves of a square. Returns (x, y, side); ``pad_ratio`` of the side separates them."""
    order = np.argsort(-h, kind="stable")
    side = float(np.sqrt((w * h).sum())) * 1.05 + 1e-12
    for _ in range(40):
        pad = pad_ratio * side
        ws, hs = w[order] + pad, h[order] + pad
        side = max(side, float(ws.max()) * 1.0001)
        cum = np.concatenate([[0.0], np.cumsum(ws)])
        x, y = np.empty_like(ws), np.empty_like(ws)
        i, top = 0, 0.0
        while i < ws.size:
            j = max(i + 1, int(np.searchsorted(cum, cum[i] + side, side="right")) - 1)
            x[i:j], y[i:j] = cum[i:j] - cum[i], top
            top += hs[i]
            i = j
        if top <= side:
            break
        side *= max(1.01, (top / side) ** 0.5)
    out_x, out_y = np.empty_like(x), np.empty_like(y)
    out_x[order], out_y[order] = x + pad / 2, y + pad / 2
    return out_x, out_y, side


def _depth_layers(vertices: torch.Tensor, faces: torch.Tensor, label: torch.Tensor, size: int = 1024, max_layers: int = 6) -> torch.Tensor:
    """Per face, which sheet it lies on among the faces that look along the same axis, counted from the front.

    A flap over a surface (hair over a shoulder) looks along the same axis as the surface under it and can be
    joined to it at its root, so connectivity alone would put both in one chart, on top of each other. The faces
    of each axis are drawn from the side they face; those seen at their centre are the first sheet, the rest is
    drawn again for the next. A face counts as seen when the face drawn at its centre is itself or touches it.
    """
    from ..raster.rasterize import rasterize

    lo = vertices.min(0).values
    scale = 2.0 / (vertices.max(0).values - lo).max().clamp(min=1e-12)
    unit = (vertices - lo) * scale - 1.0  # in [-1, 1], same scale on every axis
    layer = torch.zeros(faces.shape[0], dtype=torch.long, device=faces.device)
    for group in range(6):
        axis, towards = group % 3, 1.0 if group < 3 else -1.0
        ndc = torch.stack([unit[:, (axis + 1) % 3], unit[:, (axis + 2) % 3], -towards * unit[:, axis]], 1)
        rest = (label == group).nonzero().squeeze(1)
        for depth in range(max_layers):
            if rest.numel() == 0:
                break
            layer[rest] = depth
            sub = faces[rest]
            drawn = rasterize(ndc, sub, size, size)[0]
            centre = ndc[sub].mean(1)
            pixel = ((centre[:, :2] + 1) * 0.5 * size).long().clamp(0, size - 1)
            front = drawn[pixel[:, 1], pixel[:, 0]]
            touches = (sub[front.clamp(min=0)][:, :, None] == sub[:, None, :]).any(2).any(1)
            seen = (front < 0) | touches
            if bool(seen.all()) or not bool(seen.any()):
                break
            rest = rest[~seen]
    return layer


def _unwrap_box(mesh: Mesh, min_facing: float = 0.2, smoothing: int = 8, pad_ratio: float = 1 / 2048, min_fill: float = 0.35,
                split_rounds: int = 6) -> Mesh:
    """Charts of connected faces that look along the same axis, each projected along it and packed on shelves.

    Linear in the mesh size and indifferent to its topology. A face first takes the axis its normal is closest
    to; ``smoothing`` rounds of voting with its neighbours then merge small charts, a face only moving to an axis
    its normal makes at least ``min_facing`` with, which bounds the stretch to ``1 / min_facing``. Texel density
    is uniform up to that stretch; there are more seams than a real parametrisation gives. Faces of one axis that
    lie behind others of that axis go to separate charts (``_depth_layers``), so charts do not fold onto themselves.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    v, f = mesh.vertices.float(), mesh.faces.long()
    normals = mesh.face_normals()
    facing = torch.cat([normals, -normals], 1)  # how much a face looks along +x +y +z -x -y -z
    label = facing.argmax(1)
    pairs = _face_pairs(f, mesh.num_vertices)
    both = torch.cat([pairs, pairs.flip(1)])
    for _ in range(smoothing):
        votes = torch.zeros(f.shape[0], 6, device=v.device)
        votes.index_put_((both[:, 0], label[both[:, 1]]), torch.ones(both.shape[0], device=v.device), accumulate=True)
        votes[torch.arange(f.shape[0], device=v.device), label] += 0.5
        label = votes.masked_fill(facing < min_facing, -1).argmax(1)
    sheet = label * 8 + _depth_layers(v, f, label)
    linked = pairs[sheet[pairs[:, 0]] == sheet[pairs[:, 1]]].cpu().numpy()
    graph = coo_matrix((np.ones(linked.shape[0], dtype=bool), (linked[:, 0], linked[:, 1])), shape=(f.shape[0],) * 2)
    chart = torch.as_tensor(connected_components(graph, directed=False)[1], dtype=torch.long, device=v.device)

    # A chart is packed by its bounding box. One that fills little of its box (a ring, a spiral) is cut in four
    # at the middle of the box until its pieces fill theirs.
    axis_f = label % 3
    tri = v[f]  # (F, 3, 3)
    pick = torch.stack([(axis_f + 1) % 3, (axis_f + 2) % 3], 1)[:, None, :].expand(-1, 3, -1)
    flat = tri.gather(2, pick)  # (F, 3, 2) projected corners
    area = ((flat[:, 1, 0] - flat[:, 0, 0]) * (flat[:, 2, 1] - flat[:, 0, 1]) - (flat[:, 1, 1] - flat[:, 0, 1]) * (flat[:, 2, 0] - flat[:, 0, 0])).abs() / 2
    centre = flat.mean(1)
    for _ in range(split_rounds):
        chart = torch.unique(chart, return_inverse=True)[1]
        n = int(chart.max()) + 1
        index2 = chart[:, None, None].expand(-1, 3, 2).reshape(-1, 2)
        lo = torch.full((n, 2), float("inf"), device=v.device).scatter_reduce_(0, index2, flat.reshape(-1, 2), "amin")
        hi = torch.full((n, 2), float("-inf"), device=v.device).scatter_reduce_(0, index2, flat.reshape(-1, 2), "amax")
        box = (hi - lo).prod(1)
        fill = torch.zeros(n, device=v.device).index_add_(0, chart, area) / box.clamp(min=1e-20)
        sparse = (fill < min_fill) & (box > 1e-5 * area.sum())
        if not bool(sparse.any()):
            break
        quadrant = (centre > ((lo + hi) / 2)[chart]).long()
        chart = torch.where(sparse[chart], n + chart * 4 + quadrant[:, 0] * 2 + quadrant[:, 1], chart)
    chart = torch.unique(chart, return_inverse=True)[1]
    num_charts = int(chart.max()) + 1

    # one vertex per (chart, original vertex)
    corner = (chart[:, None] * mesh.num_vertices + f).reshape(-1)
    uniq, inv = torch.unique(corner, return_inverse=True)
    index, vertex_chart = uniq % mesh.num_vertices, uniq // mesh.num_vertices
    axis = torch.zeros(num_charts, dtype=torch.long, device=v.device).scatter_(0, chart, axis_f)[vertex_chart]
    p = v[index]
    u_axis, v_axis = (axis + 1) % 3, (axis + 2) % 3
    uv = torch.stack([p.gather(1, u_axis[:, None])[:, 0], p.gather(1, v_axis[:, None])[:, 0]], 1)
    lo = torch.full((num_charts, 2), float("inf"), device=v.device).scatter_reduce_(0, vertex_chart[:, None].expand(-1, 2), uv, "amin")
    hi = torch.full((num_charts, 2), float("-inf"), device=v.device).scatter_reduce_(0, vertex_chart[:, None].expand(-1, 2), uv, "amax")
    size = (hi - lo).cpu().numpy().astype(np.float64)
    x, y, side = _pack_shelves(size[:, 0], size[:, 1], pad_ratio)
    origin = torch.as_tensor(np.stack([x, y], 1), dtype=torch.float32, device=v.device)
    out = mesh.select_vertices(index, inv.reshape(-1, 3))
    out.uvs = ((uv - lo[vertex_chart] + origin[vertex_chart]) / side).clamp_(0, 1)
    return out


def uv_unwrap(mesh: Mesh, method: Optional[str] = None) -> Mesh:
    """
    Give a mesh texture coordinates.

    Args:
        mesh ([`Mesh`]):
            The mesh.
        method (`str`, *optional*):
            `"xatlas"` gives the fewest seams but takes minutes above about 100,000 faces and far longer on
            non-manifold meshes. `"box"` builds charts of connected faces that look along the same axis and
            projects each along that axis; it takes seconds at any size and cuts intricate shapes into many
            charts. `"per_triangle"` gives every triangle its own chart. By default xatlas when it is installed
            and the mesh has at most 50,000 faces, `"box"` otherwise.

    Returns:
        [`Mesh`]: A mesh with `uvs` in `[0, 1]`. Vertices are duplicated along seams, so it has more vertices
        than the input and the same triangles.
    """
    if method is None:
        method = "box"
        if mesh.num_faces <= 50_000:
            try:
                import xatlas  # noqa: F401

                method = "xatlas"
            except ImportError:
                pass
    if method == "xatlas":
        return _unwrap_xatlas(mesh).to(mesh.device)
    if method == "box":
        return _unwrap_box(mesh)
    if method == "per_triangle":
        return _unwrap_per_triangle(mesh).to(mesh.device)
    raise ValueError(f"unknown UV method {method!r}")
