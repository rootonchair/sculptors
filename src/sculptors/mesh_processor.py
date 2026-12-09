"""Mesh processors: a model's output to finished meshes (``postprocess``), and meshes to model inputs (``preprocess``).

One class per kind of output a model decodes to: ``SDFMeshProcessor`` for a signed distance field,
``DualGridMeshProcessor`` for a flexible dual grid with attributes on voxels and ``FlexiCubesMeshProcessor`` for
FlexiCubes features on voxels. ``MeshProcessor`` is their interface and does no work: extraction, repair and face
reduction differ per kind of output, so each class owns its own.
"""

from __future__ import annotations

from typing import List, Optional, Union

import torch
import torch.nn.functional as F

from .configuration_utils import register_to_config
from .geom.dual_grid import flexible_dual_grid_to_mesh
from .geom.extract import extract_surface
from .geom.flexicubes import sparse_flexicubes_to_mesh, split_features
from .geom.sdf import closest_point_on_mesh, mesh_to_sdf, normalize_to_unit_cube, watertight
from .geom.simplify import cluster_decimate, decimate
from .geom.topology import fill_holes as _fill_holes
from .geom.topology import remove_small_components, topology_report
from .geom.uv import uv_unwrap
from .processing_utils import BatchFeature, BaseProcessor
from .raster.bake import bake_reference_attribute, bake_voxels
from .sparse.tensor import SparseTensor
from .utils import logging
from .utils.mesh import Material, Mesh
from .utils.sdf import SDFGrid

logger = logging.get_logger(__name__)


class MeshProcessor(BaseProcessor):
    """
    Base class of the mesh processors, which turn what a model's decoder outputs into a finished mesh, as
    `VaeImageProcessor` turns latents into images in 🤗 Diffusers. A mesh processor holds a config and no weights.

    This class defines the interface and does no work of its own, because the work depends on the kind of output:
    a signed distance field, a flexible dual grid and FlexiCubes features are extracted, repaired and reduced in
    different ways. There is one subclass per kind of output, [`SDFMeshProcessor`], [`DualGridMeshProcessor`] and
    [`FlexiCubesMeshProcessor`], and a model's own processor is a thin subclass of the one for its output.

    A subclass implements [`~MeshProcessor.postprocess`], which takes the decoder's output and the `output_type`
    of the pipeline's call, and decides for itself how the mesh is reduced to a face budget. A subclass for a
    model that takes a mesh as input also implements [`~MeshProcessor.preprocess`].

    To repair or simplify a mesh of your own, call the functions the processors are built on:
    `sculptors.geom.watertight`, `sculptors.geom.fill_holes` and `sculptors.geom.decimate`.

    Class attributes:

    - **output_types** (`Tuple[str, ...]`) -- The values `postprocess` accepts for `output_type`.
    """

    output_types = ("mesh",)

    @register_to_config
    def __init__(self):
        super().__init__()

    def preprocess(self, *args, **kwargs) -> BatchFeature:
        """
        Turn meshes into the inputs of a model. Implemented by the processors of models that take a mesh.

        Raises:
            `NotImplementedError`: If the model of this processor takes no mesh as input.
        """
        raise NotImplementedError(f"{type(self).__name__} prepares no input: its model does not take a mesh")

    def postprocess(self, *args, **kwargs):
        """
        Turn the output of a model's decoder into a mesh. Implemented by every subclass, with the arguments its
        kind of output needs.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement postprocess")


class SDFMeshProcessor(MeshProcessor):
    """
    Mesh processor for models that work on a signed distance field, sampled on a lattice as an `SDFGrid`. It
    holds a config and no weights.

    [`~SDFMeshProcessor.postprocess`] extracts the zero level set of a field with surface nets and, when a
    `face_count` is given, reduces the mesh towards it by quadric edge collapse. A pipeline calls it with the
    `output_type` of its own call. The surface of a field is closed, so nothing has to be repaired.

    [`~SDFMeshProcessor.preprocess`] goes the other way: it turns meshes into the sparse signed distance band a
    model with a field as input consumes. Its steps are: normalise the mesh into the cube
    `[-half_extent, half_extent]^3`, leaving `pad_voxels` free on every side; compute the exact unsigned distance
    inside a band of `band_voxels` around the surface; and give it a sign by flood fill from outside, which also
    makes an open mesh watertight.

    [`TripoSGMeshProcessor`] is the processor of the supported model of this kind.

    Args:
        resolution (`int`, *optional*, defaults to 256):
            The number of lattice points per axis of `preprocess`.
        band_voxels (`float`, *optional*, defaults to 3.0):
            The half width of the band around the surface, in voxels.
        half_extent (`float`, *optional*, defaults to 0.5):
            The half side of the cube the mesh is normalised into.
        pad_voxels (`float`, *optional*, defaults to 4.0):
            The margin left free between the mesh and the faces of the cube, in voxels.
        shell_voxels (`float`, *optional*, defaults to 0.87):
            The thickness given to the surface when it is flood filled, in voxels. It closes gaps narrower than
            this.
    """

    output_types = ("mesh", "sdf")

    @register_to_config
    def __init__(self, resolution: int = 256, band_voxels: float = 3.0, half_extent: float = 0.5,
                 pad_voxels: float = 4.0, shell_voxels: float = 0.87):
        super().__init__()

    def _preprocess(self, mesh: Mesh, resolution: Optional[int] = None):
        """
        Process one mesh.

        Args:
            mesh ([`Mesh`]):
                The mesh.
            resolution (`int`, *optional*):
                The number of lattice points per axis. Defaults to the configured one.

        Returns:
            `tuple`: The sparse `SDFGrid` of the normalised mesh, and the normalisation, whose `undo(mesh)` maps a
            result back to the scale and position of the input.
        """

        cfg = self.config
        r = resolution or cfg["resolution"]
        half = cfg["half_extent"]
        voxel = 2 * half / (r - 1)
        normalized, transform = normalize_to_unit_cube(mesh, half, padding=cfg["pad_voxels"] * voxel)
        bounds = torch.tensor([[-half] * 3, [half] * 3])
        grid = mesh_to_sdf(normalized, r, bounds, cfg["band_voxels"], cfg["shell_voxels"])
        return grid, transform

    def preprocess(self, meshes: Union[Mesh, List[Mesh]], resolution: Optional[int] = None,
                 return_tensors: Optional[str] = "pt") -> BatchFeature:
        """
        Process one mesh or a batch.

        Args:
            meshes ([`Mesh`] or `List[Mesh]`):
                The mesh or meshes.
            resolution (`int`, *optional*):
                The number of lattice points per axis. Defaults to the configured one.
            return_tensors (`str`, *optional*, defaults to `"pt"`):
                The framework of the returned tensors. Only `"pt"` is supported.

        Returns:
            [`BatchFeature`]: `sdf`, a [`SparseTensor`] with one feature, the signed distance; `sdf_grids`, the same
            data as one `SDFGrid` per mesh; and `transform`, the normalisation of each mesh (a single one for a
            single mesh), whose `undo(mesh)` maps a result back.
        """

        self._check_return_tensors(return_tensors)
        single = isinstance(meshes, Mesh)
        meshes = [meshes] if single else list(meshes)
        grids: List[SDFGrid] = []
        transforms = []
        for m in meshes:
            g, t = self._preprocess(m, resolution)
            grids.append(g)
            transforms.append(t)
        coords = torch.cat([torch.cat([torch.full_like(g.coords[:, :1], i), g.coords], 1) for i, g in enumerate(grids)])
        feats = torch.cat([g.values for g in grids])[:, None]
        sdf = SparseTensor(coords, feats, grids[0].resolution, len(grids))
        return BatchFeature(sdf=sdf, sdf_grids=grids, transform=transforms[0] if single else transforms)

    def postprocess(self, sdfs: Union[SDFGrid, Mesh, List[SDFGrid], List[Mesh]], output_type: str = "mesh",
                    face_count: Optional[int] = None, remesh: bool = False, resolution: Optional[int] = None,
                    hard_budget: bool = False, return_reports: bool = False):
        """
        Turn one field or a batch into meshes.

        Without `face_count` and `remesh` the result is the surface as it is extracted, and a mesh passed in is
        returned unchanged: nothing is closed or simplified unless asked.

        Args:
            sdfs (`SDFGrid`, [`Mesh`] or a `list` of them):
                The field or fields the decoder was sampled into. A [`Mesh`] is accepted too and skips the
                extraction, so that a mesh the pipeline returned can be reduced further.
            output_type (`str`, *optional*, defaults to `"mesh"`):
                `"mesh"` extracts the surface. `"sdf"` returns the fields themselves, on the CPU.
            face_count (`int`, *optional*):
                The target number of triangles, reached by quadric edge collapse. It is a target, not a
                guarantee: the collapse keeps the topology and can stop above it, as it does on a mesh with open
                or non-manifold edges. `None` keeps the mesh as it is extracted, about `6 * resolution^2`
                triangles.
            remesh (`bool`, *optional*, defaults to `False`):
                For a [`Mesh`]: rebuild it first as the surface of its own signed distance field, through
                [`~SDFMeshProcessor.preprocess`]. This closes a mesh that is not watertight, and thickens thin
                sheets by about a grid cell. Scale and position are kept.
            resolution (`int`, *optional*):
                The grid resolution of the rebuild. Defaults to the configured one.
            hard_budget (`bool`, *optional*, defaults to `False`):
                Guarantee `faces <= face_count` with a pass that ignores topology when the regular collapse stops
                short. Needs meshoptimizer.
            return_reports (`bool`, *optional*, defaults to `False`):
                Whether to also return a report per mesh.

        Returns:
            [`Mesh`], `SDFGrid` or a `list` of them: One result per input, as a list when a list was given. A
            mesh from a field is on the CPU; a mesh from a mesh is on the device of the input. With
            `return_reports=True`, a tuple of that and a list with one report per mesh: `face_count` (the
            achieved count), `target_face_count`, `remeshed`, and the topology checks `watertight`,
            `boundary_edges`, `non_manifold_edges` and `connected_components`.

        Examples:

        ```py
        >>> grids = pipe.decode_latents(latents, resolution=512)
        >>> meshes = pipe.mesh_processor.postprocess(grids, face_count=50_000)

        >>> # a mesh of your own, rebuilt closed and reduced
        >>> low = sc.SDFMeshProcessor().postprocess(sc.load_mesh("scan.stl"), face_count=6000, remesh=True)
        ```
        """
        if output_type not in self.output_types:
            raise ValueError(f"unknown output_type {output_type!r}; available: {self.output_types}")
        single = isinstance(sdfs, (SDFGrid, Mesh))
        items = [sdfs] if single else list(sdfs)
        if output_type == "sdf":
            if not all(isinstance(item, SDFGrid) for item in items):
                raise ValueError('output_type="sdf" takes fields, not meshes')
            grids = [g.to("cpu") for g in items]
            return grids[0] if single else grids
        results, reports = [], []
        for item in items:
            is_field = isinstance(item, SDFGrid)
            m = extract_surface(item).to("cpu") if is_field else item
            rebuild = remesh and not is_field
            if rebuild or face_count is not None:
                if m.num_faces == 0:
                    raise ValueError("cannot process an empty mesh")
                if m.material is not None:
                    logger.warning("Post-processing changes the faces: the result has no UVs and no material.")
                metadata, device, m = dict(m.metadata), m.device, Mesh(m.vertices.cpu(), m.faces.cpu())
                if rebuild:
                    with logging.log_step(logger, "postprocess: rebuild closed through a signed distance field"):
                        inputs = self.preprocess(meshes=m, resolution=resolution)
                        m = inputs.transform.undo(extract_surface(inputs.sdf_grids[0]))
                if face_count is not None:
                    with logging.log_step(logger, "postprocess: simplify") as note:
                        m = decimate(m, face_count, hard_budget=hard_budget)
                        note["detail"] = f"to {m.num_faces:,} faces"
                m = Mesh(m.vertices, m.faces, metadata={**metadata, "target_face_count": face_count, "remeshed": bool(rebuild)}).to(device)
            results.append(m)
            if return_reports:
                reports.append({"face_count": m.num_faces, "remeshed": bool(rebuild), "target_face_count": face_count, **topology_report(m)})
        out = results[0] if single else results
        return (out, reports) if return_reports else out


def _per_item(values, n: int, name: str) -> list:
    """`values` for each of `n` items: a list of `n`, or one value for all."""
    if isinstance(values, (list, tuple)):
        if len(values) != n:
            raise ValueError(f"got {n} shapes and {len(values)} {name}")
        return list(values)
    return [values] * n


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
        face_count (`int`, *optional*, defaults to 1000000):
            The default number of triangles of a finished mesh: the target of the original's export.
        texture_size (`int`, *optional*, defaults to 4096):
            The default side of the baked textures in pixels, as in the original's export.
        remesh_resolution (`int`, *optional*, defaults to 512):
            The default grid resolution of the rebuild.
        project (`float`, *optional*, defaults to 0.0):
            The default fraction of the way the vertices move back to the raw surface. The original's export
            does not move them.
        voxel_margin (`float`, *optional*, defaults to 0.5):
            How far outside its voxel a dual vertex may sit, in voxels.
    """

    output_types = ("mesh", "raw")

    @register_to_config
    def __init__(self, face_count: int = 1_000_000, texture_size: int = 4096, remesh_resolution: int = 512, project: float = 0.0,
                 voxel_margin: float = 0.5):
        super().__init__()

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
        Turn the decoders' output for one image into a mesh: the raw one, or a finished, textured one. A list of
        shapes gives a list of meshes, with the other inputs given per shape as lists or shared.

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
                The number of triangles of the result. Defaults to the configured one, 1,000,000.
            texture_size (`int`, *optional*):
                The side of the baked textures in pixels. Defaults to the configured one, 4096.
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
        >>> final = pipe.mesh_processor.postprocess(*raw, device="cuda")  # the original's settings: 1,000,000 faces, 4096 px
        ```
        """
        if isinstance(shape, (list, tuple)):  # a list of shapes: one result each, the other inputs per shape or shared
            n = len(shape)
            return [self.postprocess(s, c, a, r, output_type=output_type, face_count=face_count, texture_size=texture_size,
                                     remesh=remesh, project=project, uv_method=uv_method, common_frame=common_frame,
                                     device=device, metadata=metadata)
                    for s, c, a, r in zip(shape, _per_item(voxel_coords, n, "voxel_coords"), _per_item(voxel_attrs, n, "voxel_attrs"),
                                          _per_item(voxel_resolution, n, "voxel_resolution"))]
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
            with logging.log_step(logger, f"postprocess: rebuild closed at {remesh}"):
                mesh = watertight(cluster_decimate(mesh, 3_000_000), remesh).to(mesh.device)
        with logging.log_step(logger, "postprocess: simplify") as note:
            mesh = remove_small_components(decimate(mesh, face_count))
            note["detail"] = f"to {mesh.num_faces:,} faces"
        nearest: dict = {}  # the raw mesh's vertex tree, shared by the two uses below
        if remesh and project:
            # Rebuilding and simplifying leave the surface a few voxels off the raw one. Where two sheets lie that
            # close, a patch can end up nearer the wrong one and take its colour; pulling the vertices back avoids it.
            with logging.log_step(logger, "postprocess: project to the raw surface"):
                v = mesh.vertices
                mesh = Mesh(v + project * (closest_point_on_mesh(raw, v, cache=nearest) - v), mesh.faces)
        if not remesh:
            mesh = _fill_holes(mesh, max_edges=64)
        material = None
        if voxel_attrs is not None:
            with logging.log_step(logger, "postprocess: unwrap"):
                mesh = uv_unwrap(mesh, uv_method)
            with logging.log_step(logger, f"postprocess: bake {texture_size} px textures"):
                tex, _ = bake_voxels(mesh, voxel_coords, voxel_attrs, voxel_resolution, texture_size,
                                     reference=raw, reference_cache=nearest)
            tex = tex.clamp(0, 1).cpu()
            material = Material(**{k: tex[..., PBR_LAYOUT[k]] for k in ("base_color", "metallic", "roughness")})
        vertices = 2.0 * self.to_common_frame(mesh.vertices) if common_frame else mesh.vertices
        return Mesh(vertices, mesh.faces, uvs=mesh.uvs, material=material,
                    metadata={**(metadata or {}), "resolution": voxel_resolution}).to("cpu")


class FlexiCubesMeshProcessor(MeshProcessor):
    """
    Mesh processor for models whose decoder outputs FlexiCubes features: on every voxel, a signed field and a
    deformation for its eight corners, the weights of the cube, and optionally a colour for every corner. It
    holds a config and no weights.

    [`~FlexiCubesMeshProcessor.postprocess`] turns those features into a mesh with a colour per vertex, and that
    mesh into a finished one: simplified, unwrapped, with the colours baked into a texture. A pipeline calls
    `postprocess` with the `output_type` of its own call; after `output_type="raw"` you call it yourself, as many
    times as needed.

    [`TrellisMeshProcessor`] is the processor of the supported model of this kind.

    Args:
        face_count (`int`, *optional*):
            A fixed default number of triangles of a finished mesh. By default the number follows from
            `simplify_ratio`.
        simplify_ratio (`float`, *optional*, defaults to 0.95):
            The share of the raw mesh's triangles removed when no `face_count` is given: the original's export
            removes 95%.
        texture_size (`int`, *optional*, defaults to 1024):
            The default side of the baked texture in pixels.
    """

    output_types = ("mesh", "raw")

    @register_to_config
    def __init__(self, face_count: Optional[int] = None, simplify_ratio: float = 0.95, texture_size: int = 1024):
        super().__init__()

    def flexicubes_to_mesh(self, decoded: SparseTensor) -> Mesh:
        """
        Extract the mesh of FlexiCubes features.

        Args:
            decoded ([`SparseTensor`]):
                The output of the mesh decoder for one shape: per voxel, 53 features, or 101 with colours, before
                their activations.

        Returns:
            [`Mesh`]: The raw mesh on the CPU, in the model's frame, inside `[-0.5, 0.5]^3`. With colours, its
            `vertex_attrs` hold `"color"`, the RGB colour of every vertex in `[0, 1]`, and `"normal_map"`, the
            three further channels the model predicts next to it.
        """
        parts = split_features(decoded.feats.float())
        r = decoded.resolution
        # the field is shifted inwards by a cell, as the original does
        vertices, faces, colors = sparse_flexicubes_to_mesh(decoded.coords[:, 1:], parts["sdf"][..., 0] - 1.0 / r, parts["deform"],
                                                            parts["weights"], parts.get("color"), r)
        attrs = {} if colors is None else {"color": colors[:, :3].cpu(), "normal_map": colors[:, 3:].cpu()}
        return Mesh(vertices.cpu(), faces.cpu(), vertex_attrs=attrs)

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

    def postprocess(self, shape: Union[SparseTensor, Mesh], output_type: str = "mesh", face_count: Optional[int] = None,
                    texture: bool = True, texture_size: Optional[int] = None, uv_method: Optional[str] = None,
                    common_frame: bool = True, device=None, metadata: Optional[dict] = None) -> Mesh:
        """
        Turn the decoder's output for one shape into a mesh: the raw one, or a finished, textured one. A list of
        shapes gives a list of meshes.

        The steps are:

        0. Extract the raw mesh from the features, when `shape` is the decoder's output and not a mesh already.
           With `output_type="raw"` that mesh is the result.
        1. Simplify to `face_count` triangles and drop small floating pieces.
        2. Unwrap UVs.
        3. Bake the vertex colours of the raw mesh into a texture, reading each texel at the closest point of
           the raw mesh.

        Args:
            shape ([`SparseTensor`] or [`Mesh`]):
                The output of the mesh decoder, or the raw mesh already extracted from it: an entry of
                `raw_meshes` in the output of a pipeline called with `output_type="raw"`.
            output_type (`str`, *optional*, defaults to `"mesh"`):
                `"mesh"` returns the finished mesh. `"raw"` returns the raw mesh, in the model's frame, and uses
                none of the arguments below.
            face_count (`int`, *optional*):
                The number of triangles of the result. Defaults to the configured one, or without one to the raw
                mesh's count less the configured `simplify_ratio`: 5% of it, as in the original's export.
            texture (`bool`, *optional*, defaults to `True`):
                Whether to unwrap the mesh and bake its colours. Without it, or when the raw mesh has no
                colours, the result has no UVs and no material.
            texture_size (`int`, *optional*):
                The side of the baked texture in pixels. Defaults to the configured one, 1024.
            uv_method (`str`, *optional*):
                The method of `sculptors.geom.uv_unwrap`. By default xatlas below 50,000 faces when it is
                installed, and a box projection above.
            common_frame (`bool`, *optional*, defaults to `True`):
                Put the result in the frame of every finished mesh: turned y up as the original's export does, and
                scaled by two into `[-1, 1]^3`. `False` keeps the model's frame.
            device (`str` or `torch.device`, *optional*):
                Where the mesh work and the baking run. Defaults to the device of the raw mesh, the CPU.
            metadata (`dict`, *optional*):
                Entries for the `metadata` of the result.

        Returns:
            [`Mesh`]: The finished mesh on the CPU, with UVs and a `material` holding the base colour when it
            was textured.

        Examples:

        ```py
        >>> out = pipe(prompt="a wooden chair", generator=generator, output_type="raw")
        >>> preview = pipe.mesh_processor.postprocess(out.raw_meshes[0], face_count=10_000, texture_size=512)
        >>> final = pipe.mesh_processor.postprocess(out.raw_meshes[0], face_count=100_000, texture_size=2048)
        ```
        """
        if isinstance(shape, (list, tuple)):  # a list of shapes: one result each
            return [self.postprocess(s, output_type=output_type, face_count=face_count, texture=texture, texture_size=texture_size,
                                     uv_method=uv_method, common_frame=common_frame, device=device, metadata=metadata) for s in shape]
        cfg = self.config
        face_count = cfg.face_count if face_count is None else face_count
        texture_size = cfg.texture_size if texture_size is None else texture_size
        if output_type not in self.output_types:
            raise ValueError(f"unknown output_type {output_type!r}; available: {self.output_types}")
        raw_mesh = self.flexicubes_to_mesh(shape) if isinstance(shape, SparseTensor) else shape
        if output_type == "raw":
            return raw_mesh
        raw = raw_mesh.to(device) if device is not None else raw_mesh
        mesh = Mesh(raw.vertices, raw.faces)
        if face_count is None:  # the original's export removes a share of the faces, not down to a fixed number
            face_count = max(4, round(mesh.num_faces * (1.0 - cfg.simplify_ratio)))
        with logging.log_step(logger, "postprocess: simplify") as note:
            if mesh.num_faces > face_count:
                mesh = decimate(mesh, face_count)
            mesh = remove_small_components(mesh)
            note["detail"] = f"to {mesh.num_faces:,} faces"
        material = None
        colors = raw.vertex_attrs.get("color")
        if texture and colors is not None and mesh.num_faces:
            with logging.log_step(logger, "postprocess: unwrap"):
                mesh = uv_unwrap(mesh, uv_method)
            with logging.log_step(logger, f"postprocess: bake a {texture_size} px texture"):
                tex, _ = bake_reference_attribute(mesh, raw, colors, texture_size)
            material = Material(base_color=tex.clamp(0, 1).cpu())
        vertices = mesh.vertices
        if common_frame:  # a deformed corner on the border of the grid can sit half a cell outside the cube
            vertices = (2.0 * self.to_common_frame(vertices)).clamp(-1.0, 1.0)
        return Mesh(vertices, mesh.faces, uvs=mesh.uvs, material=material, metadata=dict(metadata or {})).to("cpu")
