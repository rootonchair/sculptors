"""TRELLIS.2 mesh post-processing: the decoders' raw output to a finished, textured mesh."""

from __future__ import annotations

from typing import Optional

import torch

from ...configuration_utils import register_to_config
from ...geom.sdf import closest_point_on_mesh, watertight
from ...geom.simplify import cluster_decimate, decimate
from ...geom.topology import fill_holes, remove_small_components
from ...geom.uv import uv_unwrap
from ...processors.processing_utils import ProcessorMixin
from ...raster.bake import bake_voxels
from ...utils.mesh import Material, Mesh

PBR_LAYOUT = {"base_color": slice(0, 3), "metallic": slice(3, 4), "roughness": slice(4, 5), "alpha": slice(5, 6)}


def to_gltf_frame(v: torch.Tensor, source_frame: str = "z_up") -> torch.Tensor:
    """Vertices in a model's own frame to the y-up frame of glTF, as the original's export gives them."""
    if source_frame == "z_up":  # TRELLIS.2
        return torch.stack([v[:, 0], v[:, 2], -v[:, 1]], 1)
    # Pixal3D, y up with the camera on +z: the original exports through TRELLIS.2's z-up conversion and then turns
    # the result. Together that is half a turn about the vertical axis.
    return torch.stack([-v[:, 0], v[:, 1], -v[:, 2]], 1)


class Trellis2MeshProcessor(ProcessorMixin):
    """
    Turns the raw output of the TRELLIS.2 decoders into a finished, textured mesh. It is the `mesh_processor` of
    [`Trellis2Pipeline`] and [`Pixal3DPipeline`], which build it themselves; it holds a config and no weights.

    The decoders give a mesh of millions of triangles with open and non-manifold edges, and PBR attributes on
    voxels. [`~Trellis2MeshProcessor.postprocess`] rebuilds, simplifies, unwraps and bakes them. The pipeline
    calls it for every image with `output_type="mesh"`; with `output_type="raw"` you call it yourself, as many
    times as needed.

    Args:
        face_count (`int`, *optional*, defaults to 200000):
            The default number of triangles of a finished mesh.
        texture_size (`int`, *optional*, defaults to 2048):
            The default side of the baked textures in pixels.
        remesh_resolution (`int`, *optional*, defaults to 512):
            The default grid resolution of the rebuild.
        project (`float`, *optional*, defaults to 0.5):
            The default fraction of the way the vertices move back to the raw surface.
        source_frame (`str`, *optional*, defaults to `"z_up"`):
            The frame the raw meshes are in: `"z_up"` for TRELLIS.2, `"y_up"` for Pixal3D, whose frame has the
            image's up as +y and the camera on +z. It decides how a result is turned into the common frame.
    """

    @register_to_config
    def __init__(self, face_count: int = 200_000, texture_size: int = 2048, remesh_resolution: int = 512, project: float = 0.5,
                 source_frame: str = "z_up"):
        if source_frame not in ("z_up", "y_up"):
            raise ValueError(f"unknown source_frame {source_frame!r}")

    def postprocess(self, raw_mesh: Mesh, voxel_coords: Optional[torch.Tensor] = None, voxel_attrs: Optional[torch.Tensor] = None,
                    voxel_resolution: Optional[int] = None, face_count: Optional[int] = None, texture_size: Optional[int] = None,
                    remesh: Optional[int] = "default", project: Optional[float] = None, uv_method: Optional[str] = None,
                    common_frame: bool = True, device=None, metadata: Optional[dict] = None) -> Mesh:
        """
        Turn the raw output of one image into a finished, textured mesh.

        The steps are:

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
            raw_mesh ([`Mesh`]):
                The mesh the shape decoder gives, in the model's frame: an entry of `raw_meshes` in the output.
            voxel_coords (`torch.Tensor` of shape `(N, 3)`, *optional*):
                The integer coordinates of the surface voxels: an entry of `voxel_coords`. Without it and
                `voxel_attrs` the result is untextured.
            voxel_attrs (`torch.Tensor` of shape `(N, 6)`, *optional*):
                The PBR attributes of those voxels: an entry of `voxel_attrs`.
            voxel_resolution (`int`, *optional*):
                The resolution of the voxel grid: an entry of `resolutions`.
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
        vertices = 2.0 * to_gltf_frame(mesh.vertices, cfg.source_frame) if common_frame else mesh.vertices
        return Mesh(vertices, mesh.faces, uvs=mesh.uvs, material=material,
                    metadata={**(metadata or {}), "resolution": voxel_resolution}).to("cpu")
