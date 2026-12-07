"""MeshProcessor: watertighting, unit-cube normalisation and sparse SDF voxelisation."""

from __future__ import annotations

from typing import List, Optional, Union

import torch

from ..utils.mesh import Mesh
from ..utils.sdf import SDFGrid
from ..geom.sdf import mesh_to_sdf, normalize_to_unit_cube
from ..sparse.tensor import SparseTensor
from .processing_utils import BatchFeature, ProcessorMixin


class MeshProcessor(ProcessorMixin):
    """
    Turns raw meshes into the sparse signed distance band an SDF-based model or step consumes. It holds a config
    and no weights.

    The steps are: normalise the mesh into the cube `[-half_extent, half_extent]^3`, leaving `pad_voxels` free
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
