"""TRELLIS mesh processor: FlexiCubes features to a finished mesh."""

from __future__ import annotations

from ...mesh_processor import FlexiCubesMeshProcessor


class TrellisMeshProcessor(FlexiCubesMeshProcessor):
    """
    Mesh processor of TRELLIS. Its mesh decoder outputs FlexiCubes features with a colour per corner on a `256^3`
    grid, so everything is inherited from [`FlexiCubesMeshProcessor`]: `postprocess` extracts the mesh, simplifies
    it to 5% of its triangles as the original's export does, unwraps it and bakes the vertex colours into a 1024 px
    texture.

    The original bakes its texture differently, by rendering the Gaussians the model also decodes to; that path
    is not ported, so the texture here carries the detail of the 256 grid and no more.
    """
