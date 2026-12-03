"""Output objects, one per task. A field is filled or None; its name never depends on ``output_type``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from ..utils.mesh import Mesh
from .pipeline_utils import PipelineOutput


@dataclass
class MeshOutput(PipelineOutput):
    """Mesh-to-mesh and mesh-texturing pipelines. ``reports``: one dict per mesh, when the pipeline has
    something to say about it (achieved face count, whether it was remeshed, topology checks)."""

    meshes: Optional[List[Mesh]] = None
    reports: Optional[List[Dict[str, Any]]] = None


@dataclass
class ImageTo3DOutput(PipelineOutput):
    """Image-to-3D pipelines. ``meshes`` with ``output_type="mesh"``: export-ready, y up, inside [-1, 1]^3.
    ``latents`` with ``output_type="latent"``. A model with an intermediate of its own subclasses this."""

    meshes: Optional[List[Mesh]] = None
    latents: Optional[Any] = None
