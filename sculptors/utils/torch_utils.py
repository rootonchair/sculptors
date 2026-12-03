from __future__ import annotations

from typing import Optional, Sequence

import torch


def randn_tensor(shape: Sequence[int], generator=None, device=None, dtype=None) -> torch.Tensor:
    """Gaussian noise drawn on the generator's device (CPU by default), then moved.

    Drawing on the CPU keeps a seed reproducible across GPUs, as in diffusers. A list of generators draws
    one sample of the batch from each.
    """
    if isinstance(generator, (list, tuple)):
        if len(generator) != shape[0]:
            raise ValueError(f"got {len(generator)} generators for a batch of {shape[0]}")
        return torch.cat([randn_tensor((1, *shape[1:]), g, device, dtype) for g in generator])
    gen_device = generator.device if generator is not None else torch.device("cpu")
    return torch.randn(tuple(shape), generator=generator, device=gen_device, dtype=torch.float32).to(device=device, dtype=dtype)
