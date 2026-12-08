"""Non-neural geometry stages: plain functions on core types."""

from .extract import extract_surface, surface_nets
from .field import sample_field
from .flexicubes import flexicubes, sparse_flexicubes_to_mesh, split_features
from .sdf import (
    NormalizationTransform,
    closest_point_on_mesh,
    closest_point_on_triangle,
    lathe_rebuild,
    mesh_to_sdf,
    normalize_to_unit_cube,
    unsigned_distance_band,
    watertight,
)
from .simplify import build_lods, cluster_decimate, decimate
from .topology import connected_components, edge_face_counts, fill_holes, is_watertight, merge_vertices, remove_small_components, topology_report
from .uv import uv_unwrap
from .voxels import sample_voxels, voxelize_surface
