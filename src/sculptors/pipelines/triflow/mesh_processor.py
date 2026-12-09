"""TriFlow's mesh processor: a mesh to the voxels and the SDF band the model takes, and a nearest-vertex field back
to a mesh by watershed clustering and constrained quadric edge collapse."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Union

import numpy as np
import torch

from ...configuration_utils import register_to_config
from ...geom.voxels import voxelize_surface
from ...mesh_processor import MeshProcessor
from ...processing_utils import BatchFeature
from ...sparse.tensor import SparseTensor
from ...utils import logging
from ...utils.mesh import Mesh
from .constrained_qem import collapse_short_edges, simplify_constrained
from .geometry import (SurfaceIndex, coarse_children, geodesic_bilateral_filter, pack_mesh, priority_watershed,
                       split_long_edges, target_quadrics)

logger = logging.get_logger(__name__)


@dataclass
class TriFlowShape:
    """
    One mesh as [`TriFlowMeshProcessor.preprocess`] prepares it, in voxel units of the fine grid.

    Args:
        voxel_coords (`torch.Tensor` of shape `(num_voxels, 3)`):
            The voxels of the fine grid the surface passes through: where the nearest-vertex field is decoded.
        coarse_coords (`torch.Tensor` of shape `(num_coarse_voxels, 3)`):
            The voxels of the coarse grid the surface passes through; the band is taken on their fine voxels.
        sdf_coords (`torch.Tensor` of shape `(num_band_voxels, 3)`):
            The voxels of the band around the surface the SDF VAE encodes.
        sdf_values (`torch.Tensor` of shape `(num_band_voxels,)`):
            Their signed distance in units of the band's half width, in `[-1, 1]`, negative inside.
        dense_vertices (`np.ndarray` of shape `(num_vertices, 3)`):
            The vertices of the input with its long edges split: the mesh the result is simplified from.
        dense_faces (`np.ndarray` of shape `(num_faces, 3)`):
            Its triangles.
        center (`torch.Tensor` of shape `(3,)`):
            The centre of the input's bounding box.
        scale (`float`):
            Voxels per unit of the input.
        resolution (`int`):
            The side of the fine grid.
    """

    voxel_coords: torch.Tensor
    coarse_coords: torch.Tensor
    sdf_coords: torch.Tensor
    sdf_values: torch.Tensor
    dense_vertices: np.ndarray
    dense_faces: np.ndarray
    center: torch.Tensor
    scale: float
    resolution: int

    def to_input_frame(self, vertices: torch.Tensor) -> torch.Tensor:
        """Map vertices from voxel units back to the scale and position of the input."""
        return (vertices - self.resolution / 2) / self.scale + self.center.to(vertices)


class TriFlowMeshProcessor(MeshProcessor):
    """
    Mesh processor of [`TriFlowPipeline`]. It holds a config and no weights.

    [`~TriFlowMeshProcessor.preprocess`] does what TriFlow's inference does to its input: it scales the mesh into a
    grid of `resolution^3` voxels with `padding` coarse voxels free on every side, collapses edges shorter than
    `min_edge_length` voxels, finds the voxels the surface passes through, takes the signed distance on the fine
    voxels of the coarse voxels the surface passes through, keeps the band within `resolution / sdf_scale` voxels,
    and splits every edge of `remesh_edge_length` voxels or more for the final simplification.

    [`~TriFlowMeshProcessor.postprocess`] turns a decoded nearest-vertex field into a mesh as the original's
    `topology_flow2mesh_QEM` does: it smooths the field's targets with a geodesic bilateral filter, projects them
    onto the dense mesh, groups the dense mesh's vertices around seeds by a priority watershed, and simplifies the
    dense mesh by constrained quadric edge collapse with every seed pulled towards its target.

    Args:
        resolution (`int`, *optional*, defaults to 512):
            The side of the fine grid.
        latent_resolution (`int`, *optional*, defaults to 64):
            The side of the coarse grid, that of the latents.
        padding (`float`, *optional*, defaults to 1.5):
            The margin around the mesh, in coarse voxels.
        min_edge_length (`float`, *optional*, defaults to 1.0):
            Edges of the input shorter than this many voxels are collapsed first.
        remesh_edge_length (`float`, *optional*, defaults to 2.0):
            Edges of the dense mesh are split until shorter than this many voxels.
        sdf_scale (`float`, *optional*, defaults to 128.0):
            The SDF VAE takes the signed distance in units of the grid's side times this factor, and the band
            where that is within `[-1, 1]`.
        smoothing_hops (`int`, *optional*, defaults to 6):
            The reach of the bilateral filter, in steps between face-adjacent voxels.
        smoothing_sigma_s (`float`, *optional*, defaults to 1.0):
            The spatial width of the filter, in steps.
        smoothing_sigma_r (`float`, *optional*, defaults to 1.0):
            The range width of the filter, in voxels.
        root_threshold (`float`, *optional*, defaults to 0.5):
            Voxels whose offset to their target is at most this on every axis nominate a seed.
        merge_threshold (`float`, *optional*, defaults to 1.0):
            Edges between two groups collapse only when shorter than this many voxels.
        target_position_weight (`float`, *optional*, defaults to 0.1):
            The weight of a seed's pull towards its target, per vertex of its group.
        max_error (`float`, *optional*, defaults to 12.0):
            The largest area-normalised quadric error a collapse may have.
    """

    @register_to_config
    def __init__(self, resolution: int = 512, latent_resolution: int = 64, padding: float = 1.5, min_edge_length: float = 1.0,
                 remesh_edge_length: float = 2.0, sdf_scale: float = 128.0, smoothing_hops: int = 6,
                 smoothing_sigma_s: float = 1.0, smoothing_sigma_r: float = 1.0, root_threshold: float = 0.5,
                 merge_threshold: float = 1.0, target_position_weight: float = 0.1, max_error: float = 12.0):
        super().__init__()

    # -- preprocess -----------------------------------------------------------------------------------------------
    def _preprocess(self, mesh: Mesh) -> TriFlowShape:
        cfg = self.config
        res, ratio = cfg["resolution"], cfg["resolution"] // cfg["latent_resolution"]
        if mesh.num_faces == 0:
            raise ValueError("cannot process an empty mesh")
        v = mesh.vertices.double().cpu()
        lo, hi = v.min(0).values, v.max(0).values
        center, size = (lo + hi) / 2, float((hi - lo).max())
        scale = (res - 2 * cfg["padding"] * ratio) / size if size > 0 else 1.0
        grid_v = ((v - center) * scale + res / 2).float().double().numpy()  # MeshLib keeps float32 points
        with logging.log_step(logger, "preprocess: collapse short edges") as note:
            gv, gf = pack_mesh(grid_v, mesh.faces.cpu().numpy())
            gv, gf = collapse_short_edges(gv, gf, cfg["min_edge_length"])
            note["detail"] = f"{len(mesh.faces):,} -> {len(gf):,} faces"
        with logging.log_step(logger, "preprocess: voxelize"):
            vt, ft = torch.as_tensor(gv), torch.as_tensor(gf)
            voxels = voxelize_surface(vt, ft, res)
            coarse = voxelize_surface(vt / ratio, ft, cfg["latent_resolution"])
        with logging.log_step(logger, "preprocess: signed distance band") as note:
            band = res / cfg["sdf_scale"]
            children = coarse_children(coarse.numpy(), ratio)
            sdf = SurfaceIndex(gv, gf).signed_distance(children + 0.5, max_distance=band + 1.0)
            # the original stores the distance in half precision, in units of the grid's side, and scales it there
            value = torch.as_tensor(np.nan_to_num(sdf / res, nan=1.0)).half() * torch.tensor(cfg["sdf_scale"], dtype=torch.float16)
            keep = value.abs() <= 1.0
            note["detail"] = f"{int(keep.sum()):,} voxels"
        with logging.log_step(logger, "preprocess: split long edges") as note:
            dv, df = split_long_edges(gv, gf, cfg["remesh_edge_length"])
            note["detail"] = f"{len(df):,} faces"
        return TriFlowShape(voxels, coarse, torch.as_tensor(children)[keep].int(), value[keep].float(), dv, df,
                            center.float(), float(scale), res)

    def preprocess(self, meshes: Union[Mesh, List[Mesh]], return_tensors: Optional[str] = "pt") -> BatchFeature:
        """
        Prepare one mesh or a batch for [`TriFlowPipeline`].

        Args:
            meshes ([`Mesh`] or `List[Mesh]`):
                The mesh or meshes, closed or not.
            return_tensors (`str`, *optional*, defaults to `"pt"`):
                Only `"pt"` is supported.

        Returns:
            [`BatchFeature`]: `shapes`, one [`TriFlowShape`] per mesh; `sdf`, the band of every mesh as one
            [`SparseTensor`] on the fine grid with the scaled distance as its only feature; and `voxel_coords`, the
            surface voxels of every mesh as `(num_voxels, 4)` rows `[batch, x, y, z]`.
        """
        self._check_return_tensors(return_tensors)
        meshes = [meshes] if isinstance(meshes, Mesh) else list(meshes)
        shapes = [self._preprocess(m) for m in meshes]
        res = self.config["resolution"]
        batch = lambda c, i: torch.cat([torch.full((len(c), 1), i, dtype=torch.int32), c.int()], 1)
        sdf = SparseTensor(torch.cat([batch(s.sdf_coords, i) for i, s in enumerate(shapes)]),
                           torch.cat([s.sdf_values for s in shapes])[:, None], res, len(shapes))
        voxels = torch.cat([batch(s.voxel_coords, i) for i, s in enumerate(shapes)])
        return BatchFeature(shapes=shapes, sdf=sdf, voxel_coords=voxels)

    # -- postprocess ----------------------------------------------------------------------------------------------
    def postprocess(self, field: SparseTensor, shapes: Union[TriFlowShape, List[TriFlowShape]], face_count: Union[int, List[int]] = 4000,
                    backend: Optional[str] = None, output_type: str = "mesh") -> Union[Mesh, List[Mesh]]:
        """
        Turn decoded nearest-vertex fields into meshes.

        Args:
            field ([`SparseTensor`]):
                On the surface voxels of every mesh, the offset from the voxel's centre to its nearest vertex, in
                units of the grid's side (3 channels).
            shapes (`TriFlowShape` or `List[TriFlowShape]`):
                What `preprocess` returned for the mesh or the meshes, in batch order.
            face_count (`int` or `List[int]`, *optional*, defaults to 4000):
                The target number of triangles, for all meshes or per mesh. It is a target: the collapse stops at
                `max_error` and under its constraints.
            backend (`str`, *optional*):
                The constrained edge collapse to use, see `simplify_constrained`.
            output_type (`str`, *optional*, defaults to `"mesh"`):
                Only `"mesh"`: the field is the decoder's output, which the pipeline returns as `"field"`.

        Returns:
            [`Mesh`] or `List[Mesh]`: One mesh per shape, at the scale and position of its input, on the CPU; a list
            when a list of shapes was given.
        """
        if output_type != "mesh":
            raise ValueError(f"unknown output_type {output_type!r}; available: ('mesh',)")
        single = isinstance(shapes, TriFlowShape)
        shapes = [shapes] if single else list(shapes)
        counts = face_count if isinstance(face_count, (list, tuple)) else [face_count] * len(shapes)
        results = []
        for i, (shape, target) in enumerate(zip(shapes, counts)):
            rows = field.coords[:, 0] == i
            coords = field.coords[rows, 1:].cpu().numpy()
            offsets = field.feats[rows].double().cpu().numpy() * shape.resolution
            v, f = self.field_to_mesh(shape, coords, offsets, int(target), backend)
            results.append(Mesh(shape.to_input_frame(torch.as_tensor(v).float()), torch.as_tensor(f)))
        return results[0] if single else results

    def field_to_mesh(self, shape: TriFlowShape, coords: np.ndarray, offsets: np.ndarray, face_count: int,
                      backend: Optional[str] = None):
        """
        One field to a mesh, in voxel units: the original's `topology_flow2mesh_QEM`.

        Args:
            shape ([`TriFlowShape`]):
                The prepared input.
            coords (`np.ndarray` of shape `(num_voxels, 3)`):
                The voxels of the field.
            offsets (`np.ndarray` of shape `(num_voxels, 3)`):
                The offset from each voxel's centre to its nearest vertex, in voxels.
            face_count (`int`):
                The target number of triangles.

        Returns:
            `Tuple[np.ndarray, np.ndarray]`: The vertices and triangles.
        """
        cfg = self.config
        dense_v, dense_f = shape.dense_vertices, shape.dense_faces
        centers = coords.astype(float) + 0.5
        with logging.log_step(logger, "postprocess: smooth the field"):
            target = geodesic_bilateral_filter(coords, centers + offsets, cfg["smoothing_hops"], cfg["smoothing_sigma_s"],
                                               cfg["smoothing_sigma_r"])
        with logging.log_step(logger, "postprocess: project onto the surface"):
            target = SurfaceIndex(dense_v, dense_f).closest(target)[0].astype(np.float32)  # MeshLib returns float32
        with logging.log_step(logger, "postprocess: watershed") as note:
            targets, seeds = priority_watershed(dense_v, dense_f, coords, target - centers, cfg["root_threshold"])
            note["detail"] = f"{len(np.unique(seeds[seeds >= 0])):,} groups"
        ids, counts = np.unique(seeds, return_counts=True)
        weights = np.zeros(len(dense_v))
        weights[ids] = counts * cfg["target_position_weight"]  # as in the original, -1 (no group) lands on the last vertex
        with logging.log_step(logger, "postprocess: constrained edge collapse") as note:
            v, f = simplify_constrained(dense_v, dense_f, face_count, cfg["max_error"], target_quadrics(targets, weights),
                                        seeds.astype(np.int32), cfg["merge_threshold"], backend=backend)
            v, f = pack_mesh(v, f)
            note["detail"] = f"{len(f):,} faces"
        return v, f
