"""Evaluation harness: surface and topology metrics with stated conventions."""

from ..geom.topology import connected_components, topology_report
from .metrics import (
    chamfer_distance,
    evaluate_mesh,
    f_score,
    face_count_error,
    non_manifold_edge_ratio,
    normal_consistency,
    sample_surface,
    surface_metrics,
)
