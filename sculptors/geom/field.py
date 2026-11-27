"""Sample an implicit field (a function of points) into a sparse SDFGrid.

Vecset models decode a shape as a function ``points -> signed value``. Querying
a full 512^3 lattice costs 134M decoder calls, so this samples a coarse lattice
densely and then only refines around the surface, doubling the resolution per
level. The result is a sparse band ready for ``extract_surface``.
"""

from __future__ import annotations

from typing import Callable, Sequence, Union

import torch

from ..core.sdf import SDFGrid

_OFFSETS = torch.stack(torch.meshgrid(*[torch.arange(-1, 2)] * 3, indexing="ij"), -1).reshape(-1, 3)


def _levels(resolution: int, coarse_resolution: int):
    """(coarse cells, number of doublings) with ``coarse * 2**n == resolution`` and coarse >= coarse_resolution."""
    n = 0
    while resolution % 2 == 0 and resolution // 2 >= coarse_resolution:
        resolution //= 2
        n += 1
    return resolution, n


def _near_surface(values: torch.Tensor, known: torch.Tensor, band: Union[None, float, str]) -> torch.Tensor:
    """Lattice points with a known point of the opposite sign in their 3^3 neighbourhood, or within ``band`` of zero."""
    pool = torch.nn.functional.max_pool3d
    neg = ((values < 0) & known).float()[None, None]
    pos = ((values >= 0) & known).float()[None, None]
    active = ((pool(neg, 3, 1, 1) > 0) & (pool(pos, 3, 1, 1) > 0))[0, 0] & known
    if band == "auto" and active.any():
        # How far from zero the field gets one cell away from the surface, measured where the surface was found.
        band = float(torch.quantile(values[active].abs()[:1_000_000], 0.9))
    if isinstance(band, float):
        active |= known & (values.abs() < band)
    return active


def sample_field(
    field: Callable[[torch.Tensor], torch.Tensor],
    bounds: Union[float, Sequence[float]] = 1.0,
    resolution: int = 512,
    coarse_resolution: int = 64,
    band: Union[None, float, str] = "auto",
) -> SDFGrid:
    """Sparse SDFGrid of ``field`` around its zero level set.

    Args:
        field: ``(Q, 3) points -> (Q,) values``, negative inside. It is called with CPU float32
            points and may return values on any device; it should chunk internally if it needs to.
        bounds: half extent of the cube, or ``(xmin, ymin, zmin, xmax, ymax, zmax)``.
        resolution: cells per axis of the final lattice (it has ``resolution + 1`` points per axis).
        coarse_resolution: the densely sampled first level has at least this many cells per axis.
            Features thinner than a coarse cell can be missed; raise it for thin shapes.
        band: also refine wherever ``|value| < band`` (in the field's own units), which catches thin
            features that do not change sign between lattice points. ``"auto"`` takes the band from the
            values found next to the surface at each level; ``None`` refines at sign changes only.
    """
    if isinstance(bounds, (int, float)):
        bounds = [-bounds] * 3 + [bounds] * 3
    lo, hi = torch.tensor(bounds[:3], dtype=torch.float32), torch.tensor(bounds[3:], dtype=torch.float32)
    cells, doublings = _levels(resolution, coarse_resolution)

    def evaluate(coords: torch.Tensor, n: int) -> torch.Tensor:
        return field(lo + coords.float() / n * (hi - lo)).detach().float().cpu()

    g = torch.arange(cells + 1)
    coords = torch.stack(torch.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    values = evaluate(coords, cells)
    for _ in range(doublings):
        n = cells + 1
        dense = torch.zeros(n, n, n)
        known = torch.zeros(n, n, n, dtype=torch.bool)
        dense[coords[:, 0], coords[:, 1], coords[:, 2]] = values
        known[coords[:, 0], coords[:, 1], coords[:, 2]] = True
        active = _near_surface(dense, known, band).nonzero()
        cells *= 2
        # Each active point becomes its 3^3 neighbourhood on the finer lattice.
        fine = (active[:, None] * 2 + _OFFSETS[None]).reshape(-1, 3)
        fine = fine[((fine >= 0) & (fine <= cells)).all(1)]
        keys = torch.unique((fine[:, 0] * (cells + 1) + fine[:, 1]) * (cells + 1) + fine[:, 2])
        coords = torch.stack([keys // (cells + 1) ** 2, keys // (cells + 1) % (cells + 1), keys % (cells + 1)], 1)
        values = evaluate(coords, cells)
    return SDFGrid(values, cells + 1, torch.stack([lo, hi]), coords)
