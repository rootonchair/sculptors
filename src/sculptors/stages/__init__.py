"""Stages as plain functions on core types.

Neural stages are pipelines (``sculptors.pipelines``); everything else is a
function here, so any step can be swapped for another with the same types.
"""

from __future__ import annotations

from typing import List, Sequence

from ..utils.mesh import Mesh
from ..geom import decimate, extract_surface, fill_holes, lathe_rebuild, mesh_to_sdf, uv_unwrap, watertight
from ..raster import bake_texture, bake_vertex_attribute
from ..utils.export import export_to_glb, export_to_obj, export_to_ply


def build_lods(mesh: Mesh, ratios: Sequence[float] = (1.0, 0.5, 0.25, 0.125), hard_budget: bool = False) -> List[Mesh]:
    """Level-of-detail chain: one mesh per ratio of the original face count, each decimated from the previous one."""
    lods, current = [], mesh
    for ratio in ratios:
        target = max(4, int(round(mesh.num_faces * ratio)))
        current = decimate(current, target, hard_budget=hard_budget) if target < current.num_faces else current
        lods.append(current)
    return lods


__all__ = ["bake_texture", "bake_vertex_attribute", "build_lods", "decimate", "export_to_glb", "export_to_obj",
           "export_to_ply", "extract_surface", "fill_holes", "lathe_rebuild", "mesh_to_sdf", "uv_unwrap", "watertight"]
