"""Pixal3D mesh post-processing: that of TRELLIS.2, from Pixal3D's own frame."""

from __future__ import annotations

import torch

from ..trellis2.mesh_processing_trellis2 import Trellis2MeshProcessor


class Pixal3DMeshProcessor(Trellis2MeshProcessor):
    """
    Turns the raw output of the Pixal3D decoders into a finished, textured mesh. It is the `mesh_processor` of
    [`Pixal3DPipeline`], which builds it itself; it holds a config and no weights.

    The steps and the arguments are those of [`Trellis2MeshProcessor`]. The difference is the frame the raw
    meshes are in: Pixal3D's has the image's right as +x, its up as +y and the camera on +z, so a result is
    turned into the common frame differently.
    """

    @staticmethod
    def to_common_frame(vertices: torch.Tensor) -> torch.Tensor:
        """
        Turn vertices from the model's frame into the y-up frame of a finished mesh.

        The original exports through TRELLIS.2's z-up conversion and then turns the result. Together that is half
        a turn about the vertical axis.

        Args:
            vertices (`torch.Tensor` of shape `(num_vertices, 3)`):
                The positions in the model's frame.

        Returns:
            `torch.Tensor` of shape `(num_vertices, 3)`: The positions in the common frame, before scaling.
        """
        return torch.stack([-vertices[:, 0], vertices[:, 1], -vertices[:, 2]], 1)
