"""RemeshPipeline: the dummy pipeline of the mesh-to-mesh task. It has no model: it calls the mesh processor."""

from __future__ import annotations

from typing import List, Optional, Union

from ..pipelines.outputs import MeshOutput
from ..pipelines.pipeline_utils import MeshToMeshPipeline
from ..geom.topology import fill_holes as fill_boundary_loops
from ..geom.topology import is_watertight
from ..mesh_processor import SDFMeshProcessor
from ..utils.mesh import Mesh


class RemeshPipeline(MeshToMeshPipeline):
    """A mesh-to-mesh pipeline for tests: ``SDFMeshProcessor.postprocess`` behind the call of the task.

    A real pipeline of the task runs a learned retopology model. This one exists so that the task's contract, the
    one-liner and the server can be tested without one."""

    _optional_components = ("processor",)

    def __init__(self, processor: Optional[SDFMeshProcessor] = None):
        super().__init__()
        self.register_modules(processor=processor or SDFMeshProcessor(resolution=64))

    def __call__(self, mesh: Union[Mesh, List[Mesh]], *, face_count: Optional[int] = None, remesh: Union[bool, str] = "auto",
                 resolution: Optional[int] = None, fill_holes: bool = False, return_dict: bool = True):
        results, reports = [], []
        for m in [mesh] if isinstance(mesh, Mesh) else list(mesh):
            closed = is_watertight(Mesh(m.vertices.cpu(), m.faces.cpu()))
            if fill_holes and not closed:  # close the boundary loops in place of rebuilding
                m = fill_boundary_loops(Mesh(m.vertices, m.faces, metadata=dict(m.metadata)))
            rebuild = remesh is True or (remesh == "auto" and not closed and not fill_holes)  # "auto": only a mesh that is open
            result, report = self.processor.postprocess(m, face_count=face_count, remesh=rebuild, resolution=resolution, return_reports=True)
            results.append(result)
            reports.extend(report)
        return MeshOutput(results, reports) if return_dict else (results, reports)
