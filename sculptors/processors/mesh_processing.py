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
    """Turns raw meshes into the sparse SDF band an SDF-based model consumes.

    Steps: normalise to the cube ``[-half_extent, half_extent]^3`` leaving
    ``pad_voxels`` free on every side -> exact unsigned distance inside a band of
    ``band_voxels`` -> flood-fill sign (which also makes open meshes watertight).

    Returns ``sdf`` (a SparseTensor with one feature: the signed distance),
    ``sdf_grids`` (the same data as one ``SDFGrid`` per mesh) and ``transform``,
    the normalisation to undo on any output (``transform.undo(mesh)``).
    """

    def __init__(self, resolution: int = 256, band_voxels: float = 3.0, half_extent: float = 0.5,
                 pad_voxels: float = 4.0, shell_voxels: float = 0.87):
        self.register_to_config(resolution=resolution, band_voxels=band_voxels, half_extent=half_extent,
                                pad_voxels=pad_voxels, shell_voxels=shell_voxels)

    def preprocess(self, mesh: Mesh, resolution: Optional[int] = None):
        cfg = self.config
        r = resolution or cfg["resolution"]
        half = cfg["half_extent"]
        voxel = 2 * half / (r - 1)
        normalized, transform = normalize_to_unit_cube(mesh, half, padding=cfg["pad_voxels"] * voxel)
        bounds = torch.tensor([[-half] * 3, [half] * 3])
        grid = mesh_to_sdf(normalized, r, bounds, cfg["band_voxels"], cfg["shell_voxels"])
        return grid, transform

    def __call__(self, meshes: Union[Mesh, List[Mesh]], resolution: Optional[int] = None,
                 return_tensors: Optional[str] = "pt") -> BatchFeature:
        self._check_return_tensors(return_tensors)
        single = isinstance(meshes, Mesh)
        meshes = [meshes] if single else list(meshes)
        grids: List[SDFGrid] = []
        transforms = []
        for m in meshes:
            g, t = self.preprocess(m, resolution)
            grids.append(g)
            transforms.append(t)
        coords = torch.cat([torch.cat([torch.full_like(g.coords[:, :1], i), g.coords], 1) for i, g in enumerate(grids)])
        feats = torch.cat([g.values for g in grids])[:, None]
        sdf = SparseTensor(coords, feats, grids[0].resolution, len(grids))
        return BatchFeature(sdf=sdf, sdf_grids=grids, transform=transforms[0] if single else transforms)
