"""TripoSG mesh post-processing: the VAE's signed distance field to a finished mesh."""

from __future__ import annotations

from ...processors.sdf_mesh_processing import SDFMeshProcessor


class TripoSGMeshProcessor(SDFMeshProcessor):
    """
    Turns the signed distance field of the TripoSG VAE into a finished mesh. It is the `mesh_processor` of
    [`TripoSGPipeline`], which builds it itself; it holds a config and no weights.

    TripoSG's VAE decodes a signed distance field, so the work is that of [`SDFMeshProcessor`]: see its
    [`~SDFMeshProcessor.postprocess`]. The class adds nothing to it. The field is already in the common frame, y
    up inside `[-1, 1]^3`.
    """
