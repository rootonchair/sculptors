"""Texture baking: rasterize the mesh in UV space, then fill each texel from a 3D field."""

from __future__ import annotations

from typing import Callable, Optional, Tuple

import torch
import torch.nn.functional as F

from ..utils.mesh import Mesh
from .rasterize import interpolate, rasterize


def dilate_texture(tex: torch.Tensor, mask: torch.Tensor, iterations: int = 16) -> torch.Tensor:
    """Grow valid texels outwards so bilinear sampling never reads an empty one across a seam."""
    t = (tex * mask[..., None]).permute(2, 0, 1)[None]
    m = mask[None, None].to(tex.dtype)
    kernel = torch.ones(1, 1, 3, 3, device=tex.device, dtype=tex.dtype)
    for _ in range(iterations):
        if bool(m.all()):
            break
        s = F.conv2d(t.transpose(0, 1), kernel, padding=1).transpose(0, 1)
        c = F.conv2d(m, kernel, padding=1)
        grow = (m == 0) & (c > 0)
        t = torch.where(grow, s / c.clamp(min=1), t)
        m = torch.where(grow, torch.ones_like(m), m)
    return t[0].permute(1, 2, 0)


def bake_texture(
    mesh: Mesh, field: Callable[[torch.Tensor], torch.Tensor], size: int = 1024, fill: float = 0.5, dilate: int = 16
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bake ``field`` into a (size, size, C) texture.

    ``field`` maps (M, 3) surface points to (M, C) values. Returns the texture
    and the (size, size) mask of texels covered by a triangle. Texture row 0 is v = 0.
    """
    if mesh.uvs is None:
        raise ValueError("bake_texture needs a mesh with UVs; run uv_unwrap first")
    ndc = torch.cat([mesh.uvs * 2 - 1, torch.zeros_like(mesh.uvs[:, :1])], 1)
    face_idx, bary, _ = rasterize(ndc, mesh.faces, size, size)
    hit = face_idx >= 0
    points = interpolate(mesh.vertices, mesh.faces, face_idx, bary)[hit]
    values = field(points).float() if points.shape[0] else points.new_zeros(0, 1)
    tex = torch.full((size, size, values.shape[1]), fill, device=mesh.device)
    tex[hit] = values
    return dilate_texture(tex, hit, dilate) if dilate else tex, hit


def bake_voxels(mesh: Mesh, coords: torch.Tensor, attrs: torch.Tensor, resolution: int, size: int = 2048,
                aabb=((-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)), dilate: int = 16, reference: Optional[Mesh] = None,
                reference_cache: Optional[dict] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bake attributes stored on voxels (``coords`` (N, 3), ``attrs`` (N, C), see ``geom.sample_voxels``) into a
    (size, size, C) texture of a UV-mapped mesh.

    ``reference``: the surface the voxels follow, when ``mesh`` is a simplified or rebuilt version of it. Every
    texel is then read at the closest point of ``reference`` (``geom.closest_point_on_mesh``), as TRELLIS.2 does:
    a point that left that surface has the voxels of whatever lies nearby around it, and their colours with them.
    Without it, texels with no voxel around them read the nearest voxel."""
    from ..geom.sdf import closest_point_on_mesh
    from ..geom.voxels import sample_voxels

    coords, attrs = coords.to(mesh.device), attrs.to(mesh.device)

    def field(points: torch.Tensor) -> torch.Tensor:
        if reference is not None:
            points = closest_point_on_mesh(reference, points, cache=reference_cache)
        return sample_voxels(coords, attrs, resolution, points, aabb)[0]

    return bake_texture(mesh, field, size, dilate=dilate)


def bake_reference_attribute(mesh: Mesh, reference: Mesh, attr: torch.Tensor, size: int = 1024, dilate: int = 16,
                             reference_cache: Optional[dict] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bake a per-vertex attribute ``attr`` (V_ref, C) of another mesh, ``reference``, into a (size, size, C) texture
    of a UV-mapped ``mesh``: every texel reads the attribute at the closest point of ``reference``, interpolated
    over the triangle that point lies on. For a mesh that is a simplified version of the one carrying the
    attribute, such as vertex colours. ``reference_cache``: see ``geom.closest_point_on_mesh``."""
    from ..geom.sdf import closest_point_on_mesh

    attr = attr.to(mesh.device).float()
    ref_vertices, ref_faces = reference.vertices.to(mesh.device).float(), reference.faces.to(mesh.device)

    def field(points: torch.Tensor) -> torch.Tensor:
        closest, face = closest_point_on_mesh(reference, points, cache=reference_cache, return_faces=True)
        corners = ref_faces[face]
        a, b, c = (ref_vertices[corners[:, i]] for i in range(3))
        # barycentric coordinates of a point in the plane of its triangle
        v0, v1, v2 = b - a, c - a, closest - a
        d00, d01, d11, d20, d21 = (v0 * v0).sum(-1), (v0 * v1).sum(-1), (v1 * v1).sum(-1), (v2 * v0).sum(-1), (v2 * v1).sum(-1)
        denom = (d00 * d11 - d01 * d01).clamp(min=1e-20)
        wb, wc = (d11 * d20 - d01 * d21) / denom, (d00 * d21 - d01 * d20) / denom
        weights = torch.stack([1 - wb - wc, wb, wc], -1).clamp(0, 1)
        weights = weights / weights.sum(-1, keepdim=True).clamp(min=1e-8)
        return (attr[corners] * weights[..., None]).sum(1)

    return bake_texture(mesh, field, size, dilate=dilate)


def bake_vertex_attribute(mesh: Mesh, attr: torch.Tensor, size: int = 1024, dilate: int = 16) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bake a per-vertex attribute (V, C) into a texture by barycentric interpolation."""
    ndc = torch.cat([mesh.uvs * 2 - 1, torch.zeros_like(mesh.uvs[:, :1])], 1)
    face_idx, bary, _ = rasterize(ndc, mesh.faces, size, size)
    tex = interpolate(attr, mesh.faces, face_idx, bary)
    hit = face_idx >= 0
    return dilate_texture(tex, hit, dilate) if dilate else tex, hit
