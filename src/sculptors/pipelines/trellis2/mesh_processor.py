"""TRELLIS.2 mesh post-processing: the decoders' output to a finished, textured mesh."""

from __future__ import annotations

from ...processors.dual_grid_mesh_processing import DualGridMeshProcessor


class Trellis2MeshProcessor(DualGridMeshProcessor):
    """
    Turns the output of the TRELLIS.2 decoders into a finished, textured mesh. It is the `mesh_processor` of
    [`Trellis2Pipeline`], which builds it itself; it holds a config and no weights.

    TRELLIS.2's shape decoder outputs a flexible dual grid and its texture decoder PBR attributes on the same
    voxels, so the work is that of [`DualGridMeshProcessor`]: see its [`~DualGridMeshProcessor.postprocess`]. The
    class adds nothing to it. The model's frame is z up, which is the frame
    [`~DualGridMeshProcessor.to_common_frame`] converts from.
    """
