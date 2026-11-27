from __future__ import annotations

from typing import Optional, Sequence

import torch


def randn_tensor(shape: Sequence[int], generator: Optional[torch.Generator] = None, device=None, dtype=None) -> torch.Tensor:
    """Gaussian noise drawn on the generator's device (CPU by default), then moved.

    Drawing on the CPU keeps a seed reproducible across GPUs, as in diffusers.
    """
    gen_device = generator.device if generator is not None else torch.device("cpu")
    return torch.randn(tuple(shape), generator=generator, device=gen_device, dtype=torch.float32).to(device=device, dtype=dtype)
