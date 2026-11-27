from __future__ import annotations

import torch


def classifier_free_guidance(cond: torch.Tensor, uncond: torch.Tensor, guidance_scale: float, rescale: float = 0.0) -> torch.Tensor:
    """``uncond + scale * (cond - uncond)``, with optional std rescale (Lin et al. 2023) against over-saturation."""
    out = uncond + guidance_scale * (cond - uncond)
    if rescale > 0:
        dims = tuple(range(1, cond.ndim)) if cond.ndim > 2 else (-1,)
        ratio = cond.std(dim=dims, keepdim=True) / out.std(dim=dims, keepdim=True).clamp(min=1e-8)
        out = out * (rescale * ratio + (1 - rescale))
    return out
