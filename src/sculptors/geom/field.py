"""Sample an implicit field (a function of points) into a sparse SDFGrid.

Vecset models decode a shape as a function ``points -> signed value``. Querying
a full 512^3 lattice costs 134M decoder calls, so this samples a coarse lattice
densely and then only refines around the surface, doubling the resolution per
level. At the final resolution it then follows every surface it found until the
sampled band closes around it, so the extracted mesh has no open edges inside the cube.
The result is a sparse band ready for ``extract_surface``.
"""

from __future__ import annotations

from typing import Callable, Sequence, Union

import torch

from ..utils.sdf import SDFGrid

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
        # A truncated field is flat beyond its truncation distance. Where a cell is wider than that, the values
        # next to the surface are already on the plateau, and a band that high takes in every far point whose
        # value rounding has put a hair below it: the whole lattice. Half the plateau stays inside the truncation.
        band = min(band, 0.5 * float(values[known].abs().max()))
    if isinstance(band, float):
        active |= known & (values.abs() < band)
    return active


def _close_band(coords: torch.Tensor, values: torch.Tensor, n: int, evaluate: Callable, max_rounds: int):
    """Add the lattice points still missing around sign changes, until none are missing.

    Surface nets joins the four cells around a sign-changing lattice edge. If one of their
    corners was not sampled the quad is dropped and the mesh gets a hole, so those corners are
    sampled here; new samples can reveal further sign changes, hence the loop. ``n`` is points per axis.
    """
    def key(c: torch.Tensor) -> torch.Tensor:
        return (c[..., 0] * n + c[..., 1]) * n + c[..., 2]

    keys, order = key(coords).sort()
    coords, values = coords[order], values[order]
    device = coords.device
    frontier = torch.arange(coords.shape[0], device=device)
    for _ in range(max_rounds):
        missing = []
        for a in range(3):
            u, w = (a + 1) % 3, (a + 2) % 3
            step = torch.zeros(3, dtype=torch.long, device=device)
            step[a] = 1
            # Edges along this axis with a frontier point at either end, named by their lower end.
            base = torch.cat([coords[frontier], coords[frontier] - step])
            base = base[(base[:, a] >= 0) & (base[:, a] < n - 1)]
            k0, k1 = key(base), key(base + step)
            i0 = torch.searchsorted(keys, k0).clamp_(max=keys.numel() - 1)
            i1 = torch.searchsorted(keys, k1).clamp_(max=keys.numel() - 1)
            both = (keys[i0] == k0) & (keys[i1] == k1)
            cross = both & ((values[i0] < 0) != (values[i1] < 0))
            base = base[cross]
            ring = torch.zeros(18, 3, dtype=torch.long, device=device)
            ring[:, u] = torch.tensor([-1, 0, 1], device=device).repeat_interleave(3).repeat(2)
            ring[:, w] = torch.tensor([-1, 0, 1], device=device).repeat(6)
            ring[9:, a] = 1
            need = (base[:, None] + ring[None]).reshape(-1, 3)
            need = need[((need >= 0) & (need < n)).all(1)]
            nk = torch.unique(key(need))
            pos = torch.searchsorted(keys, nk).clamp_(max=keys.numel() - 1)
            missing.append(nk[keys[pos] != nk])
        new_keys = torch.unique(torch.cat(missing))
        if new_keys.numel() == 0:
            break
        new_coords = torch.stack([new_keys // n ** 2, new_keys // n % n, new_keys % n], 1)
        new_values = evaluate(new_coords)
        keys, order = torch.cat([keys, new_keys]).sort()
        coords, values = torch.cat([coords, new_coords])[order], torch.cat([values, new_values])[order]
        frontier = torch.searchsorted(keys, new_keys)
    return coords, values


def sample_field(
    field: Callable[[torch.Tensor], torch.Tensor],
    bounds: Union[float, Sequence[float]] = 1.0,
    resolution: int = 512,
    coarse_resolution: int = 64,
    band: Union[None, float, str] = "auto",
    close: bool = True,
    device: Union[str, torch.device] = "cpu",
) -> SDFGrid:
    """Sparse SDFGrid of ``field`` around its zero level set.

    Args:
        field: ``(Q, 3) points -> (Q,) values``, negative inside. It is called with float32 points
            on ``device`` and may return values on any device; it should chunk internally if it needs to.
        bounds: half extent of the cube, or ``(xmin, ymin, zmin, xmax, ymax, zmax)``.
        resolution: cells per axis of the final lattice (it has ``resolution + 1`` points per axis).
        coarse_resolution: the densely sampled first level has at least this many cells per axis.
            Features thinner than a coarse cell can be missed; raise it for thin shapes.
        band: also refine wherever ``|value| < band`` (in the field's own units), which catches thin
            features that do not change sign between lattice points. ``"auto"`` takes the band from the
            values found next to the surface at each level; ``None`` refines at sign changes only.
        close: at the final resolution, keep sampling along every surface found until the band
            closes around it. Without it a surface that leaves the refined region ends in an open edge.
        device: where the lattice bookkeeping runs and where the result lives. With millions of
            lattice points a CUDA device is several times faster than the CPU.
    """
    if isinstance(bounds, (int, float)):
        bounds = [-bounds] * 3 + [bounds] * 3
    device = torch.device(device)
    lo, hi = torch.tensor(bounds[:3], dtype=torch.float32, device=device), torch.tensor(bounds[3:], dtype=torch.float32, device=device)
    offsets = _OFFSETS.to(device)
    cells, doublings = _levels(resolution, coarse_resolution)

    def evaluate(coords: torch.Tensor, n: int) -> torch.Tensor:
        return field(lo + coords.float() / n * (hi - lo)).detach().float().to(device)

    g = torch.arange(cells + 1, device=device)
    coords = torch.stack(torch.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    values = evaluate(coords, cells)
    for _ in range(doublings):
        n = cells + 1
        dense = torch.zeros(n, n, n, device=device)
        known = torch.zeros(n, n, n, dtype=torch.bool, device=device)
        dense[coords[:, 0], coords[:, 1], coords[:, 2]] = values
        known[coords[:, 0], coords[:, 1], coords[:, 2]] = True
        active = _near_surface(dense, known, band).nonzero()
        cells *= 2
        # Each active point becomes its 3^3 neighbourhood on the finer lattice.
        fine = (active[:, None] * 2 + offsets[None]).reshape(-1, 3)
        fine = fine[((fine >= 0) & (fine <= cells)).all(1)]
        keys = torch.unique((fine[:, 0] * (cells + 1) + fine[:, 1]) * (cells + 1) + fine[:, 2])
        coords = torch.stack([keys // (cells + 1) ** 2, keys // (cells + 1) % (cells + 1), keys % (cells + 1)], 1)
        values = evaluate(coords, cells)
    if close and doublings:
        coords, values = _close_band(coords, values, cells + 1, lambda c: evaluate(c, cells), max_rounds=4 * resolution)
    return SDFGrid(values, cells + 1, torch.stack([lo, hi]).cpu(), coords)
