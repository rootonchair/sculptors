"""MeshProcessor: meshes to model inputs (``preprocess``) and generated meshes to finished ones (``postprocess``)."""

from __future__ import annotations

import warnings
from typing import List, Optional, Union

import torch

from ..utils.mesh import Mesh
from ..utils.sdf import SDFGrid
from ..geom.extract import extract_surface
from ..geom.sdf import mesh_to_sdf, normalize_to_unit_cube
from ..geom.simplify import decimate
from ..geom.topology import fill_holes as _fill_holes
from ..geom.topology import is_watertight, topology_report
from ..sparse.tensor import SparseTensor
from .processing_utils import BatchFeature, ProcessorMixin


class MeshProcessor(ProcessorMixin):
    """
    Prepares meshes for a model and finishes the meshes a model returns, as `VaeImageProcessor` does for images
    in 🤗 Diffusers. It holds a config and no weights.

    [`~MeshProcessor.preprocess`] turns raw meshes into the sparse signed distance band an SDF-based model or step
    consumes. [`~MeshProcessor.postprocess`] closes a mesh that is not watertight and reduces it to a face budget;
    the pipelines call it for `face_count`, and it works on any mesh.

    The steps of `preprocess` are: normalise the mesh into the cube `[-half_extent, half_extent]^3`, leaving `pad_voxels` free
    on every side; compute the exact unsigned distance inside a band of `band_voxels` around the surface; and
    give it a sign by flood fill from outside, which also makes an open mesh watertight.

    Args:
        resolution (`int`, *optional*, defaults to 256):
            The number of lattice points per axis.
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

    def __init__(self, resolution: int = 256, band_voxels: float = 3.0, half_extent: float = 0.5,
                 pad_voxels: float = 4.0, shell_voxels: float = 0.87):
        self.register_to_config(resolution=resolution, band_voxels=band_voxels, half_extent=half_extent,
                                pad_voxels=pad_voxels, shell_voxels=shell_voxels)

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

    def postprocess(self, meshes: Union[Mesh, List[Mesh]], face_count: Optional[int] = None, remesh: Union[bool, str] = "auto",
                    resolution: Optional[int] = None, hard_budget: bool = False, fill_holes: bool = False,
                    return_reports: bool = False):
        """
        Finish one mesh or a batch: close it if needed, and reduce it to a face budget.

        A mesh that is not watertight is rebuilt through a flood-filled signed distance field, then the mesh is
        simplified towards the budget by quadric edge collapse. No learned model is involved, so this works on
        any mesh: a generated one, a scan, a CAD export.

        Args:
            meshes ([`Mesh`] or `List[Mesh]`):
                The mesh or meshes. Scale and position are kept. The faces change, so a mesh that has UVs and a
                material loses them, with a warning.
            face_count (`int`, *optional*):
                The target number of triangles. It is a target, not a guarantee: the collapse keeps the topology
                and can stop above it. `None` keeps the density of the input, or of the remeshed surface.
            remesh (`bool` or `str`, *optional*, defaults to `"auto"`):
                `"auto"` remeshes only meshes that are not watertight, with a warning. `True` always remeshes and
                `False` never does.
            resolution (`int`, *optional*):
                The grid resolution of the remesh. Defaults to the configured one.
            hard_budget (`bool`, *optional*, defaults to `False`):
                Guarantee `faces <= face_count` with a pass that ignores topology when the regular collapse stops
                short. Needs meshoptimizer.
            fill_holes (`bool`, *optional*, defaults to `False`):
                Close boundary loops with triangle fans in place of remeshing. Used only when the mesh is not
                remeshed.
            return_reports (`bool`, *optional*, defaults to `False`):
                Whether to also return a report per mesh.

        Returns:
            [`Mesh`] or `List[Mesh]`: The finished mesh, or a list when a list was given, on the device of the
            input. With `return_reports=True`, a tuple of that and a list with one report per mesh: `face_count`
            (the achieved count), `target_face_count`, `remeshed`, and the topology checks `watertight`,
            `boundary_edges`, `non_manifold_edges` and `connected_components`.

        Examples:

        ```py
        >>> import sculptors as sc

        >>> processor = sc.MeshProcessor()
        >>> low, reports = processor.postprocess(sc.load_mesh("scan.stl"), face_count=6000, return_reports=True)
        >>> reports[0]["face_count"], reports[0]["watertight"]
        >>> sc.export_to_glb(low, "scan_low.glb")
        ```
        """
        single = isinstance(meshes, Mesh)
        results, reports = [], []
        for m in [meshes] if single else list(meshes):
            if m.num_faces == 0:
                raise ValueError("cannot process an empty mesh")
            if m.material is not None:
                warnings.warn("post-processing changes the faces: the result has no UVs and no material", stacklevel=2)
            metadata = dict(m.metadata)
            device, m = m.device, Mesh(m.vertices.cpu(), m.faces.cpu())
            closed = is_watertight(m)
            do_remesh = remesh is True or (remesh == "auto" and not closed and not fill_holes)
            if do_remesh:
                if remesh == "auto":
                    warnings.warn(
                        "input mesh is not watertight: remeshing it through a flood-filled SDF first "
                        "(pass remesh=False to skip, or fill_holes=True to only close boundary loops)", stacklevel=2)
                inputs = self.preprocess(meshes=m, resolution=resolution)
                m = inputs.transform.undo(extract_surface(inputs.sdf_grids[0]))
            elif fill_holes and not closed:
                m = _fill_holes(m)
            if face_count is not None:
                m = decimate(m, face_count, hard_budget=hard_budget)
            m = Mesh(m.vertices, m.faces, metadata={**metadata, "target_face_count": face_count, "remeshed": bool(do_remesh)})
            results.append(m.to(device))
            reports.append({"face_count": m.num_faces, "remeshed": bool(do_remesh), "target_face_count": face_count,
                            **topology_report(m)})
        out = results[0] if single else results
        return (out, reports) if return_reports else out
