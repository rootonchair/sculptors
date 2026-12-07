from __future__ import annotations

import torch


def classifier_free_guidance(cond: torch.Tensor, uncond: torch.Tensor, guidance_scale: float, rescale: float = 0.0) -> torch.Tensor:
    """
    Combine a conditional and an unconditional prediction: `uncond + guidance_scale * (cond - uncond)`.

    Args:
        cond (`torch.Tensor`):
            The prediction with the conditioning.
        uncond (`torch.Tensor`):
            The prediction without it.
        guidance_scale (`float`):
            The guidance scale. 1 returns `cond`.
        rescale (`float`, *optional*, defaults to 0.0):
            How far the result is rescaled to the standard deviation of `cond`, between 0 and 1, which counters
            over-saturation at high guidance scales.

    Returns:
        `torch.Tensor`: The guided prediction.
    """
    out = uncond + guidance_scale * (cond - uncond)
    if rescale > 0:
        dims = tuple(range(1, cond.ndim)) if cond.ndim > 2 else (-1,)
        ratio = cond.std(dim=dims, keepdim=True) / out.std(dim=dims, keepdim=True).clamp(min=1e-8)
        out = out * (rescale * ratio + (1 - rescale))
    return out
