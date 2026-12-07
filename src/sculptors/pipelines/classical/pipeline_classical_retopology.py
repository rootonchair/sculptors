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
    """
    Pipeline for mesh-to-mesh retopology without a learned model.

    A mesh that is not watertight is rebuilt through a flood-filled signed distance field, then the mesh is
    simplified towards the face budget by quadric edge collapse. The pipeline has no weights and works on any
    mesh. It is the baseline that learned retopology models are compared with.

    This pipeline inherits from [`MeshToMeshPipeline`].

    Args:
        processor ([`MeshProcessor`], *optional*):
            Turns a mesh into the signed distance field used for remeshing. Defaults to a processor at
            resolution 256.
    """
    component_names = ("processor",)
    optional_components = ("processor",)

    def __init__(self, processor: Optional[MeshProcessor] = None):
        self.register_components(processor=processor or MeshProcessor(resolution=256))

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path=None, **kwargs):
        """
        Build the pipeline. It has no weights, so `pretrained_model_name_or_path` is optional.

        Args:
            pretrained_model_name_or_path (`str` or `os.PathLike`, *optional*):
                A folder or repository holding a saved processor config. Without it a default pipeline is returned.
            kwargs (keyword arguments, *optional*):
                A `processor` to use, or arguments of [`Pipeline.from_pretrained`] when `pretrained_model_name_or_path` is given.

        Returns:
            [`ClassicalRetopologyPipeline`]
        """
        if pretrained_model_name_or_path is None:
            return cls(**{k: v for k, v in kwargs.items() if k in cls.component_names})
        return super().from_pretrained(pretrained_model_name_or_path, **kwargs)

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
        Reduce a mesh to a face budget.

        Args:
            mesh ([`Mesh`] or `List[Mesh]`):
                The mesh or meshes. Scale and position are kept. The faces change, so a mesh that has UVs and a
                material loses them, with a warning.
            face_count (`int`, *optional*):
                The target number of triangles. It is a target, not a guarantee: the collapse keeps the topology
                and can stop above it. The achieved count is in `reports`. `None` keeps the density of the input,
                or of the remeshed surface.
            remesh (`bool` or `str`, *optional*, defaults to `"auto"`):
                `"auto"` remeshes only meshes that are not watertight, with a warning. `True` always remeshes and
                `False` never does.
            resolution (`int`, *optional*):
                The grid resolution of the remesh. Defaults to the processor's.
            hard_budget (`bool`, *optional*, defaults to `False`):
                Guarantee `faces <= face_count` with a pass that ignores topology when the regular collapse stops
                short. Needs meshoptimizer.
            fill_holes (`bool`, *optional*, defaults to `False`):
                Close boundary loops with triangle fans in place of remeshing. Used only when the mesh is not
                remeshed.
            output_type (`str`, *optional*, defaults to `"mesh"`):
                Only `"mesh"` is supported.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return a [`MeshOutput`] or a tuple.

        Returns:
            [`MeshOutput`] or `tuple`:
            With `return_dict=True`, an output with `meshes` and `reports`. Each report holds `face_count` (the
            achieved count), `target_face_count`, `remeshed`, and the topology checks `watertight`,
            `boundary_edges`, `non_manifold_edges` and `connected_components`. Otherwise the tuple
            `(meshes, reports)`.

        Examples:

        ```py
        >>> import sculptors as sc

        >>> retopo = sc.ClassicalRetopologyPipeline()
        >>> out = retopo(mesh=sc.load_mesh("scan.stl"), face_count=6000)
        >>> out.reports[0]["face_count"], out.reports[0]["watertight"]
        >>> sc.export_to_glb(out.meshes[0], "scan_retopo.glb")
        ```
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
