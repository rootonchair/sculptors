from __future__ import annotations

from typing import Optional, Sequence

import torch


def randn_tensor(shape: Sequence[int], generator=None, device=None, dtype=None) -> torch.Tensor:
    """
    Draw Gaussian noise on the generator's device, the CPU by default, then move it.

    Drawing on the CPU makes a seed give the same noise on every device, as in 🤗 Diffusers.

    Args:
        shape (`Sequence[int]`):
            The shape of the tensor.
        generator (`torch.Generator` or `List[torch.Generator]`, *optional*):
            The source of randomness. A list draws one sample of the batch from each generator and must have
            `shape[0]` entries.
        device (`str` or `torch.device`, *optional*):
            The device of the result.
        dtype (`torch.dtype`, *optional*):
            The dtype of the result. The noise is drawn in float32 and cast.

    Returns:
        `torch.Tensor`: The noise.
    """
    if isinstance(generator, (list, tuple)):
        if len(generator) != shape[0]:
            raise ValueError(f"got {len(generator)} generators for a batch of {shape[0]}")
        return torch.cat([randn_tensor((1, *shape[1:]), g, device, dtype) for g in generator])
    gen_device = generator.device if generator is not None else torch.device("cpu")
    return torch.randn(tuple(shape), generator=generator, device=gen_device, dtype=torch.float32).to(device=device, dtype=dtype)
