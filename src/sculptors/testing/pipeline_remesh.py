"""RemeshPipeline: the dummy pipeline of the mesh-to-mesh task. It has no model: it calls the mesh processor."""

from __future__ import annotations

from typing import List, Optional, Union

from ..pipelines.outputs import MeshOutput
from ..pipelines.pipeline_utils import MeshToMeshPipeline
from ..processors.mesh_processing import MeshProcessor
from ..utils.mesh import Mesh


class RemeshPipeline(MeshToMeshPipeline):
    """A mesh-to-mesh pipeline for tests: ``MeshProcessor.postprocess`` behind the call of the task.

    A real pipeline of the task runs a learned retopology model. This one exists so that the task's contract, the
    one-liner and the server can be tested without one."""

    component_names = ("processor",)
    optional_components = ("processor",)

    def __init__(self, processor: Optional[MeshProcessor] = None):
        self.register_components(processor=processor or MeshProcessor(resolution=64))

    def __call__(self, mesh: Union[Mesh, List[Mesh]], *, face_count: Optional[int] = None, remesh: Union[bool, str] = "auto",
                 resolution: Optional[int] = None, fill_holes: bool = False, return_dict: bool = True):
        meshes = [mesh] if isinstance(mesh, Mesh) else list(mesh)
        results, reports = self.processor.postprocess(meshes, face_count=face_count, remesh=remesh, resolution=resolution,
                                                      fill_holes=fill_holes, return_reports=True)
        return MeshOutput(results, reports) if return_dict else (results, reports)
