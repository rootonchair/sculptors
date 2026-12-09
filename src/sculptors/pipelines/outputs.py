"""Output objects, one per task. A field is filled or None; its name never depends on ``output_type``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from ..utils.gaussians import Gaussians
from ..utils.mesh import Mesh
from ..utils.outputs import BaseOutput


@dataclass
class MeshOutput(BaseOutput):
    """
    Output of mesh-to-mesh and mesh-texturing pipelines.

    Args:
        meshes (`List[Mesh]`, *optional*):
            One [`Mesh`] per input mesh, in order.
        reports (`List[Dict[str, Any]]`, *optional*):
            One dict per mesh with what the pipeline has to say about it, such as the achieved face count,
            whether the mesh was remeshed, and topology checks. `None` when the pipeline reports nothing.
    """

    meshes: Optional[List[Mesh]] = None
    reports: Optional[List[Dict[str, Any]]] = None


@dataclass
class ImageTo3DOutput(BaseOutput):
    """
    Output of image-to-3D pipelines. A model with an intermediate result of its own subclasses this and adds a
    field for it.

    Args:
        meshes (`List[Mesh]`, *optional*):
            With `output_type="mesh"`: one finished [`Mesh`] per image, in order. Each is export-ready, lies
            inside `[-1, 1]^3`, and has a `material` when the pipeline generated a texture.
        latents (`Any`, *optional*):
            With `output_type="latent"`: the latents after the samplings, with nothing decoded. Their form is
            the pipeline's own and is described in its `__call__`.
    """

    meshes: Optional[List[Mesh]] = None
    latents: Optional[Any] = None


@dataclass
class TextTo3DOutput(BaseOutput):
    """
    Output of text-to-3D pipelines. A model with an intermediate result of its own subclasses this and adds a
    field for it.

    Args:
        meshes (`List[Mesh]`, *optional*):
            With `output_type="mesh"`: one finished [`Mesh`] per prompt, in order, as in [`ImageTo3DOutput`].
        latents (`Any`, *optional*):
            With `output_type="latent"`: the latents after the samplings, with nothing decoded.
    """

    meshes: Optional[List[Mesh]] = None
    latents: Optional[Any] = None


@dataclass
class ImageTo3DGSOutput(BaseOutput):
    """
    Output of image-to-3dgs pipelines. A model with an intermediate result of its own subclasses this and adds a
    field for it.

    Args:
        gaussians (`List[Gaussians]`, *optional*):
            With `output_type="gaussians"`: one [`Gaussians`] per image, in order, y up, inside `[-1, 1]^3`.
        latents (`Any`, *optional*):
            With `output_type="latent"`: the latents after the samplings, with nothing decoded.
    """

    gaussians: Optional[List[Gaussians]] = None
    latents: Optional[Any] = None
