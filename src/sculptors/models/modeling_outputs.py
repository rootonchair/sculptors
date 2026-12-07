"""Output objects of the models. Every model call that returns one also takes ``return_dict``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional

import torch

from ..utils.outputs import BaseOutput


@dataclass
class TransformerOutput(BaseOutput):
    """
    Output of a flow transformer.

    Args:
        sample (`torch.Tensor`):
            The prediction of the model, of the shape of the input `hidden_states`.
    """

    sample: torch.Tensor


@dataclass
class EncoderOutput(BaseOutput):
    """
    Output of the `encode` method of an autoencoder.

    Args:
        latents (`torch.Tensor`):
            The latents of the input.
    """

    latents: torch.Tensor


@dataclass
class DecoderOutput(BaseOutput):
    """
    Output of a decoder, or of the `decode` method of an autoencoder.

    Args:
        sample (`torch.Tensor` or [`SparseTensor`]):
            The decoded sample. Its form is the model's own and is described in its `forward` or `decode`.
    """

    sample: Any


@dataclass
class SparseDecoderOutput(BaseOutput):
    """
    Output of a sparse decoder that subdivides its voxels on the way up.

    Args:
        sample ([`SparseTensor`]):
            The decoded features on the voxels of the finest level.
        subdivisions (`List[torch.Tensor]`, *optional*):
            For each upsampling level, which of the eight children of every voxel exist. They guide another
            decoder to the same voxels.
    """

    sample: Any
    subdivisions: Optional[List[torch.Tensor]] = None


@dataclass
class UpsamplerOutput(BaseOutput):
    """
    Output of a feature upsampler.

    Args:
        sample (`torch.Tensor`):
            The upsampled features.
    """

    sample: torch.Tensor


@dataclass
class SegmentationOutput(BaseOutput):
    """
    Output of a segmentation network, such as a background remover.

    Args:
        logits (`torch.Tensor` of shape `(batch_size, 1, height, width)`):
            The foreground logits. Their sigmoid is the mask.
    """

    logits: torch.Tensor
