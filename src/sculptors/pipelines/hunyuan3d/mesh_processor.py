"""Hunyuan3D mesh post-processing: the VAE's occupancy field to a finished mesh."""

from __future__ import annotations

from ...mesh_processor import SDFMeshProcessor
from ...utils.mesh import Mesh
from ...utils.sdf import SDFGrid


class Hunyuan3DMeshProcessor(SDFMeshProcessor):
    """
    Turns the field of the Hunyuan3D shape VAE into a finished mesh. It is the `mesh_processor` of
    [`Hunyuan3DPipeline`], which builds it itself; it holds a config and no weights.

    The work is that of [`SDFMeshProcessor`], on the negated occupancy logits. One step is the original's own: it
    maps the extracted vertices from lattice indices with a division by `resolution + 1` where the lattice has
    `resolution` cells, which shrinks every mesh towards the lower corner of the sampled box by
    `resolution / (resolution + 1)` (0.26% at 384). It is kept so that meshes have the original's size and position.
    """

    def postprocess(self, sdfs, output_type: str = "mesh", face_count=None, **kwargs):
        single = isinstance(sdfs, (SDFGrid, Mesh))
        items = [sdfs] if single else list(sdfs)
        results = super().postprocess(items, output_type=output_type, face_count=face_count, **kwargs)
        if output_type == "mesh":
            for grid, mesh in zip(items, results):
                if isinstance(grid, SDFGrid):
                    cells = grid.resolution - 1
                    lo = grid.bounds[0].to(mesh.vertices)
                    mesh.vertices = lo + (mesh.vertices - lo) * (cells / (cells + 1))
        return results[0] if single else results
