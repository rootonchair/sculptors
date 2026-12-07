"""SDFMeshProcessor: a signed distance field to a finished mesh."""

from __future__ import annotations

from typing import List, Optional, Union

from ..geom.extract import extract_surface
from ..utils.mesh import Mesh
from ..utils.sdf import SDFGrid
from .mesh_processing import MeshProcessor


class SDFMeshProcessor(MeshProcessor):
    """
    Mesh processor for models whose decoder outputs a signed distance field, sampled on a lattice as an
    `SDFGrid`. It holds a config and no weights.

    [`~SDFMeshProcessor.postprocess`] extracts the zero level set of the field with surface nets and reduces the
    mesh to a face budget. A pipeline calls it with the `output_type` of its own call. The surface of a field is
    closed, so nothing is rebuilt.

    [`TripoSGMeshProcessor`] is the processor of the supported model of this kind. The arguments are those of
    [`MeshProcessor`].
    """

    output_types = ("mesh", "sdf")

    def postprocess(self, sdfs: Union[SDFGrid, Mesh, List[SDFGrid], List[Mesh]], output_type: str = "mesh",
                    face_count: Optional[int] = None, **kwargs):
        """
        Turn one field or a batch into meshes.

        Args:
            sdfs (`SDFGrid`, [`Mesh`] or a `list` of them):
                The field or fields the decoder was sampled into. A [`Mesh`] is accepted too and skips the
                extraction, so that a mesh the pipeline returned can be reduced further.
            output_type (`str`, *optional*, defaults to `"mesh"`):
                `"mesh"` extracts the surface. `"sdf"` returns the fields themselves, on the CPU.
            face_count (`int`, *optional*):
                The target number of triangles. `None` keeps the mesh as it is extracted, about
                `6 * resolution^2` triangles.
            kwargs (keyword arguments, *optional*):
                The other arguments of [`MeshProcessor.postprocess`]: `remesh`, which defaults to `False` here
                for an extracted surface, `hard_budget`, `fill_holes` and `return_reports`.

        Returns:
            [`Mesh`], `SDFGrid` or a `list` of them: One result per input, on the CPU, as a list when a list was
            given. With `return_reports=True`, a tuple of the meshes and one report per mesh.

        Examples:

        ```py
        >>> grids = pipe.decode_latents(latents, resolution=512)
        >>> meshes = pipe.mesh_processor.postprocess(grids, face_count=50_000)
        ```
        """
        if output_type not in self.output_types:
            raise ValueError(f"unknown output_type {output_type!r}; available: {self.output_types}")
        single = isinstance(sdfs, (SDFGrid, Mesh))
        items = [sdfs] if single else list(sdfs)
        fields = [isinstance(item, SDFGrid) for item in items]
        if output_type == "sdf":
            if not all(fields):
                raise ValueError('output_type="sdf" takes fields, not meshes')
            grids = [g.to("cpu") for g in items]
            return grids[0] if single else grids
        meshes = [extract_surface(item).to("cpu") if field else item for item, field in zip(items, fields)]
        if face_count is None and not kwargs:
            return meshes[0] if single else meshes
        if all(fields):
            kwargs.setdefault("remesh", False)  # the surface of a field is closed
        return super().postprocess(meshes[0] if single else meshes, face_count=face_count, **kwargs)
