from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from ..core.mesh import Asset, Mesh
from ..hub.pipeline_utils import PipelineOutput


@dataclass
class MeshOutput(PipelineOutput):
    meshes: List[Mesh]


@dataclass
class AssetOutput(PipelineOutput):
    assets: List[Asset]


@dataclass
class LatentOutput(PipelineOutput):
    latents: Any


@dataclass
class SDFOutput(PipelineOutput):
    sdfs: List[Any]


@dataclass
class RetopologyOutput(PipelineOutput):
    """``face_counts`` are the achieved counts; ``reports`` hold per-mesh details (remeshed, topology)."""

    meshes: List[Mesh]
    face_counts: List[int]
    reports: Optional[List[Dict[str, Any]]] = None
