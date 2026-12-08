"""FlexiCubes: a signed field on the corners of sparse voxels, with per-voxel weights, to a triangle mesh.

Port of the extraction (not the training losses) of FlexiCubes, https://github.com/nv-tlabs/FlexiCubes
(Apache-2.0, Copyright NVIDIA Corporation & Affiliates), in the variant with vertex attributes that TRELLIS uses,
and of TRELLIS's conversion from features on sparse voxels (``SparseFeatures2Mesh``, MIT).

The original fills a dense ``resolution^3`` grid and extracts from that: several GB at 256. Only the cubes the
surface crosses matter, and each of them has a corner on a voxel of the input, so this port works on those
cubes alone. The cubes are visited in the dense grid's order and the corners keep the dense grid's relative
order, which makes the vertices and faces come out exactly as from the original, in the same order.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch

from ._flexicubes_tables import check_table, dmc_table, num_vd_table

# The corners of a cube, and its twelve edges as pairs of corners, in the order of the tables.
CUBE_CORNERS = ((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1))
CUBE_EDGES = (0, 1, 1, 5, 4, 5, 0, 4, 2, 3, 3, 7, 6, 7, 2, 6, 2, 0, 3, 1, 7, 5, 6, 4)
WEIGHT_SCALE = 0.99
# The features of one voxel as a decoder outputs them, in order: per corner the signed field and a deformation, the
# weights of the cube, and optionally per corner a colour and a normal.
FEATURE_LAYOUT = {"sdf": (8, 1), "deform": (8, 3), "weights": (21,), "color": (8, 6)}


def split_features(feats: torch.Tensor) -> dict:
    """
    Cut the FlexiCubes features of a decoder into their parts.

    Args:
        feats (`torch.Tensor` of shape `(num_voxels, 53)` or `(num_voxels, 101)`):
            The features of each voxel: per corner the signed field and a deformation, the weights of the cube
            and, in the longer form, per corner a colour and a normal.

    Returns:
        `dict`: `sdf` of shape `(num_voxels, 8, 1)`, `deform` `(num_voxels, 8, 3)`, `weights`
        `(num_voxels, 21)` and, in the longer form, `color` `(num_voxels, 8, 6)`.
    """
    sizes = {name: math.prod(shape) for name, shape in FEATURE_LAYOUT.items()}
    names = list(sizes) if feats.shape[1] == sum(sizes.values()) else [n for n in sizes if n != "color"]
    if feats.shape[1] != sum(sizes[n] for n in names):
        raise ValueError(f"expected {sum(sizes.values())} or {sum(sizes.values()) - sizes['color']} feature channels, got {feats.shape[1]}")
    out, start = {}, 0
    for name in names:
        out[name] = feats[:, start:start + sizes[name]].reshape(-1, *FEATURE_LAYOUT[name])
        start += sizes[name]
    return out


def _lookup(sorted_keys: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
    """Position of every ``query`` key in ``sorted_keys``, or -1."""
    if sorted_keys.numel() == 0:
        return torch.full_like(query, -1)
    pos = torch.searchsorted(sorted_keys, query).clamp_(max=sorted_keys.numel() - 1)
    return torch.where(sorted_keys[pos] == query, pos, torch.full_like(pos, -1))


def _zero_crossing(values: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Where the line through two samples (..., 2, 1) of a field crosses zero, between the points ``x`` (..., 2, C)."""
    w = torch.cat([values[..., 1:2, :], -values[..., 0:1, :]], -2)
    return (x * w).sum(-2) / w.sum(-2)


def _case_ids(occupied: torch.Tensor, cube_coords: torch.Tensor, resolution: int) -> torch.Tensor:
    """The topology case of every surface cube from its corner occupancy (S, 8), with the ambiguous cases resolved
    by looking at the neighbour across the ambiguous face, as in the original."""
    device = occupied.device
    table = torch.tensor(check_table, dtype=torch.long, device=device)
    case_ids = (occupied.long() * (2 ** torch.arange(8, device=device))).sum(-1)
    problem = table[case_ids]
    to_check = problem[:, 0] == 1
    problem, coords = problem[to_check], cube_coords[to_check].long()
    neighbour = coords + problem[:, 1:4]
    inside = ((neighbour >= 0) & (neighbour < resolution)).all(-1)

    def key(c):
        return (c[:, 0] * resolution + c[:, 1]) * resolution + c[:, 2]

    # the cubes come in the dense grid's order, so the keys of the ambiguous ones are already sorted
    invert = inside & (_lookup(key(coords), key(neighbour)) >= 0)
    index = torch.arange(case_ids.shape[0], device=device)[to_check][invert]
    case_ids[index] = problem[invert][:, -1]
    return case_ids


def flexicubes(vertices: torch.Tensor, field: torch.Tensor, cubes: torch.Tensor, cube_coords: torch.Tensor, resolution: int,
               beta: torch.Tensor, alpha: torch.Tensor, gamma: torch.Tensor, colors: Optional[torch.Tensor] = None
               ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Extract a mesh from a signed field on the corners of a set of cubes.

    ``vertices`` (U, 3) and ``field`` (U,) are the positions and the field values of the grid corners in use,
    negative inside; ``cubes`` (M, 8) indexes them per cube, corners ordered as ``CUBE_CORNERS``, and ``cube_coords``
    (M, 3) are the integer coordinates of the cubes on the ``resolution^3`` grid. The cubes must be in the order
    of a dense grid (x, then y, then z), and the corner indices must grow with the corners' position in a dense
    ``(resolution + 1)^3`` grid: both decide the order of the result. ``beta`` (M, 12), ``alpha`` (M, 8) and
    ``gamma`` (M,) are the FlexiCubes weights after their activations; ``colors`` (U, C) are attributes carried
    to the vertices of the mesh.

    Returns the vertices (V, 3), the triangles (F, 3) and the attributes (V, C) or None. Cubes the surface does
    not cross are ignored."""
    device = vertices.device
    edges = torch.tensor(CUBE_EDGES, dtype=torch.long, device=device)
    occupied = (field < 0)[cubes]
    count = occupied.sum(-1)
    surface = (count > 0) & (count < 8)
    if not bool(surface.any()):
        empty = vertices.new_zeros((0, 3))
        return empty, torch.zeros((0, 3), dtype=torch.long, device=device), None if colors is None else colors.new_zeros((0, colors.shape[-1]))
    cubes, beta, alpha, gamma = cubes[surface], beta[surface], alpha[surface], gamma[surface]
    case_ids = _case_ids(occupied[surface], cube_coords[surface], resolution)

    # -- the grid edges the surface crosses, each with one index shared by the cubes around it
    all_edges = cubes[:, edges].reshape(-1, 2)
    # one key per edge sorts like the pair: the same order as the original's unique over rows
    unique_keys, edge_map, counts = torch.unique(all_edges[:, 0] * vertices.shape[0] + all_edges[:, 1], return_inverse=True,
                                                 return_counts=True)
    unique_edges = torch.stack([unique_keys // vertices.shape[0], unique_keys % vertices.shape[0]], 1)
    crossed = (field < 0)[unique_edges].sum(-1) == 1
    crossed_per_cube_edge = crossed[edge_map]
    counts = counts[edge_map]
    mapping = torch.full((unique_edges.shape[0],), -1, dtype=torch.long, device=device)
    mapping[crossed] = torch.arange(int(crossed.sum()), device=device)
    idx_map = mapping[edge_map].reshape(-1, 12)
    surf_edges = unique_edges[crossed]

    # -- dual vertices: one per group of crossed edges of a cube
    dmc = torch.tensor(dmc_table, dtype=torch.long, device=device)
    num_vd = torch.tensor(num_vd_table, dtype=torch.long, device=device)[case_ids]
    alpha_edges = alpha[:, edges].reshape(-1, 12, 2)
    edge_x = vertices[surf_edges.reshape(-1)].reshape(-1, 2, 3)
    edge_s = field[surf_edges.reshape(-1)].reshape(-1, 2, 1)
    edge_group, group_to_vd, group_to_cube, vd_gamma = [], [], [], []
    total = 0
    cube_index = torch.arange(cubes.shape[0], device=device)
    for num in torch.unique(num_vd):  # cubes with the same number of dual vertices together
        n = int(num)
        current = num_vd == num
        groups = dmc[case_ids[current], :n].reshape(-1, n * 7)
        to_vd = (torch.arange(int(current.sum()) * n, device=device)[:, None].repeat(1, 7) + total).reshape_as(groups)
        total += int(current.sum()) * n
        to_cube = cube_index[current][:, None].repeat(1, n * 7)
        valid = groups != -1
        edge_group.append(groups[valid])
        group_to_vd.append(to_vd[valid])
        group_to_cube.append(to_cube[valid])
        vd_gamma.append(gamma[current][:, None].repeat(1, n).reshape(-1))
    edge_group, group_to_vd, group_to_cube = torch.cat(edge_group), torch.cat(group_to_vd), torch.cat(group_to_cube)
    vd_gamma = torch.cat(vd_gamma)
    slot = group_to_cube * 12 + edge_group
    idx_group = idx_map.reshape(-1)[slot]
    x_group, s_group = edge_x[idx_group], edge_s[idx_group]
    alpha_group = alpha_edges.reshape(-1, 2)[slot].reshape(-1, 2, 1)
    beta_group = beta.reshape(-1)[slot].reshape(-1, 1)
    beta_sum = torch.zeros((total, 1), device=device).index_add_(0, group_to_vd, beta_group)
    vd = torch.zeros((total, 3), device=device).index_add_(0, group_to_vd, _zero_crossing(s_group * alpha_group, x_group) * beta_group) / beta_sum
    vd_colors = None
    if colors is not None:  # interpolated like the positions
        c_group = colors[surf_edges.reshape(-1)].reshape(-1, 2, colors.shape[-1])[idx_group]
        vd_colors = torch.zeros((total, colors.shape[-1]), device=device).index_add_(
            0, group_to_vd, _zero_crossing(s_group * alpha_group, c_group) * beta_group) / beta_sum
    vd_idx_map = torch.zeros(cubes.shape[0] * 12, dtype=torch.long, device=device).scatter(0, slot, group_to_vd)

    # -- one quad around every crossed edge that four cubes share, split along the diagonal gamma prefers
    group_mask = (counts == 4) & crossed_per_cube_edge
    group = idx_map.reshape(-1)[group_mask]
    edge_indices, order = torch.sort(group, stable=True)
    quads = vd_idx_map[group_mask][order].reshape(-1, 4)
    first = field[surf_edges[edge_indices.reshape(-1, 4)[:, 0]].reshape(-1)].reshape(-1, 2)
    flip = first[:, 0] > 0  # so that every face looks towards the positive side
    quads = torch.cat((quads[flip][:, [0, 1, 3, 2]], quads[~flip][:, [2, 3, 1, 0]]))
    quad_gamma = vd_gamma[quads.reshape(-1)].reshape(-1, 4)
    split = quad_gamma[:, 0] * quad_gamma[:, 2] > quad_gamma[:, 1] * quad_gamma[:, 3]
    faces = torch.zeros((quads.shape[0], 6), dtype=torch.long, device=device)
    faces[split] = quads[split][:, [0, 1, 2, 0, 2, 3]]
    faces[~split] = quads[~split][:, [0, 1, 3, 3, 1, 2]]
    return vd, faces.reshape(-1, 3), vd_colors


def sparse_flexicubes_to_mesh(coords: torch.Tensor, sdf: torch.Tensor, deform: torch.Tensor, weights: torch.Tensor,
                              colors: Optional[torch.Tensor] = None, resolution: int = 256
                              ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """
    Extract the mesh of FlexiCubes features on sparse voxels, as TRELLIS decodes them.

    Every voxel carries values for its eight corners, ordered as `sculptors.geom.flexicubes.CUBE_CORNERS`, and the
    weights of its cube. A corner takes the mean of what the voxels around it say. A corner of no voxel is
    outside (field 1), not deformed, with attributes 0.5.

    The original fills a dense grid and extracts from that. This works on the cubes the surface crosses alone
    and returns the same vertices and faces, in the same order.

    Args:
        coords (`torch.Tensor` of shape `(num_voxels, 3)`):
            The integer coordinates of the voxels on a `resolution^3` grid, in any order.
        sdf (`torch.Tensor` of shape `(num_voxels, 8)`):
            The signed field at the corners of each voxel, negative inside.
        deform (`torch.Tensor` of shape `(num_voxels, 8, 3)`):
            How far each corner moves from its place in the grid, before its tanh: at most half a cell.
        weights (`torch.Tensor` of shape `(num_voxels, 21)`):
            The FlexiCubes weights of each cube before their activations: 12 for its edges, 8 for its corners,
            and one that chooses how a quad is split.
        colors (`torch.Tensor` of shape `(num_voxels, 8, channels)`, *optional*):
            Attributes of the corners before their sigmoid, carried to the vertices of the mesh.
        resolution (`int`, *optional*, defaults to 256):
            The side of the voxel grid.

    Returns:
        `tuple`: The vertices `(num_vertices, 3)` inside `[-0.5, 0.5]^3`, the triangles `(num_faces, 3)`, and
        the attributes `(num_vertices, channels)` in `[0, 1]`, or `None` without `colors`.
    """
    device, r = coords.device, resolution
    corners = torch.tensor(CUBE_CORNERS, dtype=torch.long, device=device)
    coords = coords.long()

    def vertex_id(c):  # position in a dense (r + 1)^3 grid
        return (c[..., 0] * (r + 1) + c[..., 1]) * (r + 1) + c[..., 2]

    def cube_id(c):  # position in a dense r^3 grid
        return (c[..., 0] * r + c[..., 1]) * r + c[..., 2]

    # -- corner values: the mean over the voxels sharing the corner
    parts = [sdf.reshape(-1, 8, 1).float(), deform.reshape(-1, 8, 3).float()]
    if colors is not None:
        parts.append(colors.reshape(coords.shape[0], 8, -1).float())
    per_corner = torch.cat(parts, -1).flatten(0, 1)
    active_ids, inverse = torch.unique(vertex_id(coords[:, None] + corners[None]).reshape(-1), return_inverse=True)
    attrs = torch.zeros(active_ids.shape[0], per_corner.shape[-1], device=device).index_add_(0, inverse, per_corner)
    attrs = attrs / torch.bincount(inverse, minlength=active_ids.shape[0])[:, None]
    active_xyz = torch.stack([active_ids // (r + 1) ** 2, active_ids // (r + 1) % (r + 1), active_ids % (r + 1)], -1)

    # -- the cubes the surface can cross: those with a corner inside. Dense order, with their corners.
    inside = active_xyz[attrs[:, 0] < 0]
    cand = (inside[:, None] - corners[None]).reshape(-1, 3)
    cand = cand[((cand >= 0) & (cand < r)).all(-1)]
    cube_keys = torch.unique(cube_id(cand))
    cube_coords = torch.stack([cube_keys // r ** 2, cube_keys // r % r, cube_keys % r], -1)
    corner_ids = vertex_id(cube_coords[:, None] + corners[None])
    used_ids, cubes = torch.unique(corner_ids.reshape(-1), return_inverse=True)  # relabelled, order kept
    cubes = cubes.reshape(-1, 8)
    found = _lookup(active_ids, used_ids)
    values = torch.zeros(used_ids.shape[0], attrs.shape[-1], device=device)
    values[:, 0] = 1.0  # a corner of no voxel is outside
    values[found >= 0] = attrs[found[found >= 0]]
    used_xyz = torch.stack([used_ids // (r + 1) ** 2, used_ids // (r + 1) % (r + 1), used_ids % (r + 1)], -1)
    vertices = used_xyz / r - 0.5 + (1 - 1e-8) / (r * 2) * torch.tanh(values[:, 1:4])

    # -- the weights of each cube: its voxel's, or zero before activation
    voxel_keys, voxel_order = torch.sort(cube_id(coords))
    hit = _lookup(voxel_keys, cube_keys)
    w = torch.zeros(cube_keys.shape[0], 21, device=device)
    w[hit >= 0] = weights.float()[voxel_order[hit[hit >= 0]]]
    beta = torch.tanh(w[:, :12]) * WEIGHT_SCALE + 1
    alpha = torch.tanh(w[:, 12:20]) * WEIGHT_SCALE + 1
    gamma = torch.sigmoid(w[:, 20]) * WEIGHT_SCALE + (1 - WEIGHT_SCALE) / 2
    return flexicubes(vertices, values[:, 0], cubes, cube_coords, r, beta, alpha, gamma,
                      None if colors is None else torch.sigmoid(values[:, 4:]))
