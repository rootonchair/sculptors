"""TripoSG mesh post-processing: the extracted surface to a face budget."""

from __future__ import annotations

from ...processors.mesh_processing import MeshProcessor


class TripoSGMeshProcessor(MeshProcessor):
    """
    Finishes the meshes [`TripoSGPipeline`] extracts. It is the pipeline's `mesh_processor`, which the pipeline
    builds itself; it holds a config and no weights.

    TripoSG's surface comes out closed and in the common frame, so finishing it is reducing it to `face_count`:
    the [`~MeshProcessor.postprocess`] of [`MeshProcessor`], which the pipeline calls with `remesh=False`. The
    class adds nothing to it; it exists so that every model has a mesh processor of its own.
    """
