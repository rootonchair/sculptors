"""Mesh metrics for generation and retopology.

Distances are computed between point sets sampled uniformly on both surfaces.
Report the convention with every number: ``chamfer_distance`` here is the mean
of squared L2 nearest-neighbour distances, summed over both directions, on
meshes as given (normalise first to compare with unit-cube tables).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch

from ..utils.mesh import Mesh
from ..geom.topology import topology_report


def sample_surface(mesh: Mesh, num_points: int = 100_000, generator: Optional[torch.Generator] = None
                   ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Area-uniform surface samples (N, 3) and the face normal at each."""
    mesh = mesh.to("cpu")
    areas = mesh.face_areas()
    face = torch.multinomial(areas / areas.sum(), num_points, replacement=True, generator=generator)
    u = torch.rand(num_points, 2, generator=generator)
    flip = u.sum(1) > 1
    u[flip] = 1 - u[flip]
    v = mesh.vertices[mesh.faces[face]]
    points = v[:, 0] + u[:, :1] * (v[:, 1] - v[:, 0]) + u[:, 1:] * (v[:, 2] - v[:, 0])
    return points, mesh.face_normals()[face]


def _nearest(a: torch.Tensor, b: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
    from scipy.spatial import cKDTree

    return cKDTree(b.numpy()).query(a.numpy(), workers=-1)


def surface_metrics(pred: Mesh, target: Mesh, num_points: int = 100_000, f_threshold: float = 0.01, seed: int = 0
                    ) -> Dict[str, float]:
    """
    Compare the surface of a mesh with a reference, on points sampled uniformly by area on both.

    Args:
        pred ([`Mesh`]):
            The mesh to evaluate.
        target ([`Mesh`]):
            The reference mesh.
        num_points (`int`, *optional*, defaults to 100000):
            The number of points sampled on each surface.
        f_threshold (`float`, *optional*, defaults to 0.01):
            The distance under which a point counts as matched for the F-score, in the units of the meshes.
        seed (`int`, *optional*, defaults to 0):
            The seed of the sampling.

    Returns:
        `Dict[str, float]`: `chamfer_l2` (the sum of the two mean squared distances), `chamfer_l1` (the mean
        of the two mean distances), `f_score` at `f_threshold`, and `normal_consistency` (the mean absolute
        cosine between the normals at matched points, 1 for identical surfaces).
    """
    g = torch.Generator().manual_seed(seed)
    p, pn = sample_surface(pred, num_points, g)
    t, tn = sample_surface(target, num_points, g)
    d_pt, i_pt = _nearest(p, t)
    d_tp, i_tp = _nearest(t, p)
    precision, recall = float((d_pt < f_threshold).mean()), float((d_tp < f_threshold).mean())
    nc = 0.5 * (float((pn * tn[i_pt]).sum(-1).abs().mean()) + float((tn * pn[i_tp]).sum(-1).abs().mean()))
    return {
        "chamfer_l2": float((d_pt**2).mean() + (d_tp**2).mean()),
        "chamfer_l1": float(0.5 * (d_pt.mean() + d_tp.mean())),
        "f_score": 2 * precision * recall / max(precision + recall, 1e-12),
        "normal_consistency": nc,
    }


def chamfer_distance(pred: Mesh, target: Mesh, num_points: int = 100_000, seed: int = 0) -> float:
    return surface_metrics(pred, target, num_points, seed=seed)["chamfer_l2"]


def f_score(pred: Mesh, target: Mesh, threshold: float = 0.01, num_points: int = 100_000, seed: int = 0) -> float:
    return surface_metrics(pred, target, num_points, threshold, seed)["f_score"]


def normal_consistency(pred: Mesh, target: Mesh, num_points: int = 100_000, seed: int = 0) -> float:
    return surface_metrics(pred, target, num_points, seed=seed)["normal_consistency"]


def face_count_error(mesh: Mesh, target_face_count: int) -> float:
    """Relative miss of a face budget: ``(achieved - target) / target``."""
    return (mesh.num_faces - target_face_count) / target_face_count


def non_manifold_edge_ratio(mesh: Mesh) -> float:
    return topology_report(mesh)["non_manifold_edge_ratio"]


def evaluate_mesh(pred: Mesh, target: Optional[Mesh] = None, target_face_count: Optional[int] = None,
                  num_points: int = 100_000, f_threshold: float = 0.01, seed: int = 0) -> Dict[str, float]:
    """
    Compute every metric that applies to a mesh.

    Args:
        pred ([`Mesh`]):
            The mesh to evaluate.
        target ([`Mesh`], *optional*):
            A reference mesh. With it the surface metrics of `surface_metrics` are included.
        target_face_count (`int`, *optional*):
            A face budget. With it the relative miss of the budget is included.
        num_points (`int`, *optional*, defaults to 100000):
            The number of points sampled on each surface.
        f_threshold (`float`, *optional*, defaults to 0.01):
            The distance threshold of the F-score.
        seed (`int`, *optional*, defaults to 0):
            The seed of the sampling.

    Returns:
        `Dict[str, float]`: The topology counts of `sculptors.geom.topology_report`, always, and the other
        metrics when their argument is given.
    """
    out: Dict[str, float] = {"faces": pred.num_faces, "vertices": pred.num_vertices, **topology_report(pred)}
    if target is not None:
        out.update(surface_metrics(pred, target, num_points, f_threshold, seed))
    if target_face_count is not None:
        out["face_count_error"] = face_count_error(pred, target_face_count)
    return out
