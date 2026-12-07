"""DualGridMeshProcessor: a flexible dual grid with attributes on voxels to a finished, textured mesh."""

from __future__ import annotations

from typing import Optional, Union

import torch
import torch.nn.functional as F

from ..geom.dual_grid import flexible_dual_grid_to_mesh
from ..geom.sdf import closest_point_on_mesh, watertight
from ..geom.simplify import cluster_decimate, decimate
from ..geom.topology import fill_holes, remove_small_components
from ..geom.uv import uv_unwrap
from ..raster.bake import bake_voxels
from ..sparse.tensor import SparseTensor
from ..utils.mesh import Material, Mesh
from ..configuration_utils import register_to_config
from .mesh_processing import MeshProcessor

PBR_LAYOUT = {"base_color": slice(0, 3), "metallic": slice(3, 4), "roughness": slice(4, 5), "alpha": slice(5, 6)}


class DualGridMeshProcessor(MeshProcessor):
    """
    Mesh processor for models whose decoders output a flexible dual grid: per voxel, a vertex, three edge flags
    and a split weight, usually with PBR attributes on the same voxels. It holds a config and no weights.

    [`~DualGridMeshProcessor.postprocess`] turns that output into a mesh, and the mesh into a finished, textured
    one. The mesh of a dual grid has millions of triangles and open and non-manifold edges, so finishing it means
    rebuilding it closed, simplifying, unwrapping and baking the attributes. A pipeline calls `postprocess` with
    the `output_type` of its own call; after `output_type="raw"` you call it yourself, as many times as needed.

    [`Trellis2MeshProcessor`] and [`Pixal3DMeshProcessor`] are the processors of the supported models of this
    kind.

    Args:
        face_count (`int`, *optional*, defaults to 200000):
            The default number of triangles of a finished mesh.
        texture_size (`int`, *optional*, defaults to 2048):
            The default side of the baked textures in pixels.
        remesh_resolution (`int`, *optional*, defaults to 512):
            The default grid resolution of the rebuild.
        project (`float`, *optional*, defaults to 0.5):
            The default fraction of the way the vertices move back to the raw surface.
        voxel_margin (`float`, *optional*, defaults to 0.5):
            How far outside its voxel a dual vertex may sit, in voxels.
        resolution, band_voxels, half_extent, pad_voxels, shell_voxels:
            The settings of `preprocess`, as in [`MeshProcessor`].
    """

    output_types = ("mesh", "raw")

    @register_to_config
    def __init__(self, face_count: int = 200_000, texture_size: int = 2048, remesh_resolution: int = 512, project: float = 0.5,
                 voxel_margin: float = 0.5, resolution: int = 256, band_voxels: float = 3.0, half_extent: float = 0.5,
                 pad_voxels: float = 4.0, shell_voxels: float = 0.87):
        super().__init__(resolution=resolution, band_voxels=band_voxels, half_extent=half_extent, pad_voxels=pad_voxels,
                         shell_voxels=shell_voxels)

    def dual_grid_to_mesh(self, decoded: SparseTensor, voxel_resolution: int) -> Mesh:
        """
        Build the mesh of a flexible dual grid.

        Args:
            decoded ([`SparseTensor`]):
                The output of the shape decoder: per voxel, seven features before their activations. Three place
                the dual vertex in or near the voxel, three say which of the voxel's edges the surface crosses,
                and one weighs how the quad around a crossed edge is split.
            voxel_resolution (`int`):
                The resolution of the voxel grid.

        Returns:
            [`Mesh`]: The raw mesh on the CPU, in the model's frame, inside `[-0.5, 0.5]^3`.
        """
        h, margin = decoded.feats.float(), self.config.voxel_margin
        vertices, faces = flexible_dual_grid_to_mesh(
            decoded.coords[:, 1:], (1 + 2 * margin) * torch.sigmoid(h[:, 0:3]) - margin, h[:, 3:6] > 0,
            F.softplus(h[:, 6:7]), grid_size=voxel_resolution)
        return Mesh(vertices.cpu(), faces.cpu())

    @staticmethod
    def to_common_frame(vertices: torch.Tensor) -> torch.Tensor:
        """
        Turn vertices from the model's z-up frame into the y-up frame of a finished mesh, as the original's export
        does.

        Args:
            vertices (`torch.Tensor` of shape `(num_vertices, 3)`):
                The positions in the model's frame.

        Returns:
            `torch.Tensor` of shape `(num_vertices, 3)`: The positions in the common frame, before scaling.
        """
        return torch.stack([vertices[:, 0], vertices[:, 2], -vertices[:, 1]], 1)

    def postprocess(self, shape: Union[SparseTensor, Mesh], voxel_coords: Optional[torch.Tensor] = None,
                    voxel_attrs: Optional[torch.Tensor] = None, voxel_resolution: Optional[int] = None, output_type: str = "mesh",
                    face_count: Optional[int] = None, texture_size: Optional[int] = None, remesh: Optional[int] = "default",
                    project: Optional[float] = None, uv_method: Optional[str] = None, common_frame: bool = True, device=None,
                    metadata: Optional[dict] = None) -> Mesh:
        """
        Turn the decoders' output for one image into a mesh: the raw one, or a finished, textured one.

        The steps are:

        0. Build the raw mesh of the dual grid, when `shape` is the decoder's output and not a mesh already. With
           `output_type="raw"` that mesh is the result.

        1. Rebuild the raw mesh as a closed surface on a `remesh^3` grid. The raw mesh has open and non-manifold
           edges that no edge collapse gets through. Thin sheets come out as thin solids, about one grid cell
           thicker.
        2. Simplify to `face_count` triangles and drop small floating pieces.
        3. Move the vertices the fraction `project` of the way back to the raw surface, which undoes most of the
           thickening and keeps nearby sheets from taking each other's colour.
        4. Unwrap UVs.
        5. Bake base colour, metallic and roughness from the voxels into textures, reading each texel at the
           closest point of the raw mesh, as the original does.

        Args:
            shape ([`SparseTensor`] or [`Mesh`]):
                The output of the shape decoder, or the raw mesh already built from it: an entry of `raw_meshes`
                in the output of a pipeline called with `output_type="raw"`.
            voxel_coords (`torch.Tensor` of shape `(N, 3)`, *optional*):
                The integer coordinates of the surface voxels: an entry of `voxel_coords`. Without it and
                `voxel_attrs` the result is untextured.
            voxel_attrs (`torch.Tensor` of shape `(N, 6)`, *optional*):
                The PBR attributes of those voxels: an entry of `voxel_attrs`.
            voxel_resolution (`int`, *optional*):
                The resolution of the voxel grid: an entry of `resolutions`.
            output_type (`str`, *optional*, defaults to `"mesh"`):
                `"mesh"` returns the finished mesh. `"raw"` returns the raw mesh of the dual grid, in the model's
                frame, and uses none of the arguments below.
            face_count (`int`, *optional*):
                The number of triangles of the result. Defaults to the configured one, 200,000.
            texture_size (`int`, *optional*):
                The side of the baked textures in pixels. Defaults to the configured one, 2048.
            remesh (`int`, *optional*):
                The grid resolution of the rebuild. Defaults to the configured one, 512. `None` skips it;
                simplification then cannot get through the open edges and falls back to vertex clustering, which
                breaks thin parts up.
            project (`float`, *optional*):
                The fraction of the way the vertices move back to the raw surface. Defaults to the configured
                one, 0.5. 0 leaves them where simplification put them.
            uv_method (`str`, *optional*):
                The method of `sculptors.geom.uv_unwrap`. By default xatlas below 50,000 faces when it is
                installed, and a box projection above.
            common_frame (`bool`, *optional*, defaults to `True`):
                Put the result in the frame of every finished mesh: turned y up as the original's export does, and
                scaled by two into `[-1, 1]^3`. `False` keeps the model's frame.
            device (`str` or `torch.device`, *optional*):
                Where the mesh work and the baking run. Defaults to the device of the raw mesh, the CPU. A CUDA
                device is several times faster.
            metadata (`dict`, *optional*):
                Entries for the `metadata` of the result, next to `resolution`.

        Returns:
            [`Mesh`]: The finished mesh on the CPU, with UVs and a `material`. Without voxel attributes it has
            neither.

        Examples:

        ```py
        >>> out = pipe(image=image, generator=generator, output_type="raw")
        >>> raw = out.raw_meshes[0], out.voxel_coords[0], out.voxel_attrs[0], out.resolutions[0]
        >>> preview = pipe.mesh_processor.postprocess(*raw, face_count=20_000, texture_size=1024, device="cuda")
        >>> final = pipe.mesh_processor.postprocess(*raw, face_count=200_000, texture_size=4096, device="cuda")
        ```
        """
        cfg = self.config
        face_count = cfg.face_count if face_count is None else face_count
        texture_size = cfg.texture_size if texture_size is None else texture_size
        remesh = cfg.remesh_resolution if remesh == "default" else remesh
        project = cfg.project if project is None else project
        if output_type not in self.output_types:
            raise ValueError(f"unknown output_type {output_type!r}; available: {self.output_types}")
        raw_mesh = self.dual_grid_to_mesh(shape, voxel_resolution) if isinstance(shape, SparseTensor) else shape
        if output_type == "raw":
            return raw_mesh
        raw = mesh = raw_mesh.to(device) if device is not None else raw_mesh
        if remesh:
            # the rebuild samples every triangle; beyond a few triangles per grid cell they add nothing
            mesh = watertight(cluster_decimate(mesh, 3_000_000), remesh).to(mesh.device)
        mesh = remove_small_components(decimate(mesh, face_count))
        nearest: dict = {}  # the raw mesh's vertex tree, shared by the two uses below
        if remesh and project:
            # Rebuilding and simplifying leave the surface a few voxels off the raw one. Where two sheets lie that
            # close, a patch can end up nearer the wrong one and take its colour; pulling the vertices back avoids it.
            v = mesh.vertices
            mesh = Mesh(v + project * (closest_point_on_mesh(raw, v, cache=nearest) - v), mesh.faces)
        if not remesh:
            mesh = fill_holes(mesh, max_edges=64)
        material = None
        if voxel_attrs is not None:
            mesh = uv_unwrap(mesh, uv_method)
            tex, _ = bake_voxels(mesh, voxel_coords, voxel_attrs, voxel_resolution, texture_size,
                                 reference=raw, reference_cache=nearest)
            tex = tex.clamp(0, 1).cpu()
            material = Material(**{k: tex[..., PBR_LAYOUT[k]] for k in ("base_color", "metallic", "roughness")})
        vertices = 2.0 * self.to_common_frame(mesh.vertices) if common_frame else mesh.vertices
        return Mesh(vertices, mesh.faces, uvs=mesh.uvs, material=material,
                    metadata={**(metadata or {}), "resolution": voxel_resolution}).to("cpu")
