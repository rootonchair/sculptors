"""ClassicalRetopologyPipeline: the non-AI retopology baseline.

Watertight remesh through a flood-filled SDF (only when the input needs it),
then QEM decimation towards the face budget. It has no weights, works on any
mesh, and is the fallback and the ``sculptors.eval`` baseline for learned
retopology models, which follow the same call signature.
"""

from __future__ import annotations

import warnings
from typing import List, Optional, Union

import torch

from ...utils.mesh import Mesh
from ...geom.extract import extract_surface
from ...geom.simplify import decimate
from ...geom.topology import fill_holes as _fill_holes
from ...geom.topology import is_watertight, topology_report
from ..pipeline_utils import MeshToMeshPipeline
from ...processors.mesh_processing import MeshProcessor
from ..outputs import MeshOutput


class ClassicalRetopologyPipeline(MeshToMeshPipeline):
    component_names = ("processor",)
    optional_components = ("processor",)

    def __init__(self, processor: Optional[MeshProcessor] = None):
        self.register_components(processor=processor or MeshProcessor(resolution=256))

    @classmethod
    def from_pretrained(cls, repo=None, **kwargs):
        """No weights to load: without a repo this returns a default-configured pipeline."""
        if repo is None:
            return cls(**{k: v for k, v in kwargs.items() if k in cls.component_names})
        return super().from_pretrained(repo, **kwargs)

    @torch.no_grad()
    def __call__(
        self,
        mesh: Union[Mesh, List[Mesh]],
        *,
        face_count: Optional[int] = None,
        remesh: Union[bool, str] = "auto",
        resolution: Optional[int] = None,
        hard_budget: bool = False,
        fill_holes: bool = False,
        output_type: str = "mesh",
        return_dict: bool = True,
    ):
        """
        Args:
            mesh: one mesh or a list. Scale and position are kept. UVs and a material are not: the faces
                change, so a mesh that has a material loses it, with a warning.
            face_count: target triangle count. A target, not a guarantee: the achieved
                count is ``output.reports[i]["face_count"]``. None keeps the (remeshed) density.
            remesh: ``"auto"`` remeshes only meshes that are not watertight (with a warning),
                ``True`` always, ``False`` never.
            resolution: SDF grid resolution of the remesh (default: the processor's).
            hard_budget: guarantee ``faces <= face_count`` with a topology-ignoring pass
                when the regular collapse stops short (needs meshoptimizer).
            fill_holes: close boundary loops with triangle fans instead of remeshing
                (only used when the mesh is not remeshed).
        """
        if output_type != "mesh":
            raise ValueError("ClassicalRetopologyPipeline only supports output_type='mesh'")
        meshes = [mesh] if isinstance(mesh, Mesh) else list(mesh)
        results, reports = [], []
        for m in meshes:
            if m.num_faces == 0:
                raise ValueError("cannot retopologize an empty mesh")
            if m.material is not None:
                warnings.warn("retopology changes the faces: the result has no UVs and no material", stacklevel=2)
            metadata = dict(m.metadata)
            device, m = m.device, Mesh(m.vertices.cpu(), m.faces.cpu())
            closed = is_watertight(m)
            do_remesh = remesh is True or (remesh == "auto" and not closed and not fill_holes)
            if do_remesh:
                if remesh == "auto":
                    warnings.warn(
                        "input mesh is not watertight: remeshing it through a flood-filled SDF first "
                        "(pass remesh=False to skip, or fill_holes=True to only close boundary loops)", stacklevel=2)
                inputs = self.processor(meshes=m, resolution=resolution)
                m = inputs.transform.undo(extract_surface(inputs.sdf_grids[0]))
            elif fill_holes and not closed:
                m = _fill_holes(m)
            if face_count is not None:
                m = decimate(m, face_count, hard_budget=hard_budget)
            m = Mesh(m.vertices, m.faces, metadata={**metadata, "retopology": type(self).__name__, "target_face_count": face_count})
            results.append(m.to(device))
            reports.append({"face_count": m.num_faces, "remeshed": bool(do_remesh), "target_face_count": face_count,
                            **topology_report(m)})
        return MeshOutput(results, reports) if return_dict else (results, reports)
