"""TRELLIS.2: one image -> a textured mesh, in three flow-matching stages on voxels.

Port of https://github.com/microsoft/TRELLIS.2 (MIT). Stage 1 samples a 16^3 structure
latent and decodes it to the occupied voxels; stage 2 samples a shape latent on those
voxels and decodes it to a mesh; stage 3 samples a texture latent and decodes it to
PBR attributes on the surface voxels.

Work in progress: stage 1 is ported and checked against the original. The class is not
exported from ``sculptors`` until the three stages are.
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from ...hub.pipeline_utils import Pipeline
from ...utils.torch_utils import randn_tensor
from ..image_conditioning import ImageConditionMixin

SIGMA_MIN = 1e-5  # of the original's flow: x_t = (1 - t) x_0 + (sigma_min + (1 - sigma_min) t) noise


def guided_velocity(model: Callable[[torch.Tensor], torch.Tensor], sample: torch.Tensor, sigma: float, cond: torch.Tensor,
                    guidance_scale: float, guidance_rescale: float = 0.0, guidance_interval: Sequence[float] = (0.0, 1.0)
                    ) -> torch.Tensor:
    """The original's guidance: classifier-free guidance only while ``sigma`` is inside ``guidance_interval``,
    against an all-zero image embedding, with the predicted clean sample rescaled to the spread of the
    conditional one (``guidance_rescale``). ``model(context) -> velocity`` for the current sample."""
    if guidance_scale == 1 or not guidance_interval[0] <= sigma <= guidance_interval[1]:
        return model(cond)
    pos, neg = model(cond), model(torch.zeros_like(cond))
    pred = guidance_scale * pos + (1 - guidance_scale) * neg
    if guidance_rescale > 0:
        noise_level = SIGMA_MIN + (1 - SIGMA_MIN) * sigma
        dims = tuple(range(1, sample.ndim))

        def clean(v):
            return (1 - SIGMA_MIN) * sample - noise_level * v

        x0 = clean(pred)
        x0 = x0 * (guidance_rescale * clean(pos).std(dims, keepdim=True) / x0.std(dims, keepdim=True) + (1 - guidance_rescale))
        pred = ((1 - SIGMA_MIN) * sample - x0) / noise_level
    return pred


class Trellis2Pipeline(ImageConditionMixin, Pipeline):
    """Image -> occupied voxels (so far). Components: ``processor``, ``image_encoder`` (DINOv3 from
    ``transformers``), ``structure_flow``, ``structure_decoder``, ``sampler`` and an optional ``background_remover``."""

    component_names = ("processor", "image_encoder", "structure_flow", "structure_decoder", "sampler", "background_remover")
    optional_components = ("background_remover",)

    def __init__(self, processor, image_encoder, structure_flow, structure_decoder, sampler, background_remover=None):
        self.register_components(processor=processor, image_encoder=image_encoder, structure_flow=structure_flow,
                                 structure_decoder=structure_decoder, sampler=sampler, background_remover=background_remover)

    @torch.no_grad()
    def encode_image(self, image, size: int = 512) -> torch.Tensor:
        """Image(s) -> conditioning tokens (B, 5 + (size / 16)^2, D) at one conditioning size.

        As in the original these are the last layer's tokens before the encoder's own final norm,
        normalised without learned scale: class token, register tokens and patches."""
        images = self.processor.as_list(image)
        inputs = self.processor(images=images, masks=self.remove_background(images), size=size)
        with self.on_device(self.image_encoder) as enc:
            hidden = enc(inputs.pixel_values.to(self.device, enc.dtype), output_hidden_states=True).hidden_states[-1]
        return F.layer_norm(hidden.float(), hidden.shape[-1:]).to(hidden.dtype)

    def _sample(self, model, latents: torch.Tensor, cond: torch.Tensor, coords: torch.Tensor, num_inference_steps: int,
                guidance_scale: float, guidance_rescale: float, guidance_interval: Sequence[float], shift: float,
                callback: Optional[Callable] = None) -> torch.Tensor:
        self.sampler.set_timesteps(num_inference_steps, device=latents.device, shift=shift)
        cond = cond.to(latents.device)
        # The same schedule in float64, as the original computes it: one of its values lands exactly on the
        # edge of the guidance interval (0.6 with shift 3), so float32 rounding would decide whether that step is guided.
        sigmas = np.linspace(1, 0, num_inference_steps + 1)
        sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
        for i, t in enumerate(self.sampler.timesteps):
            sigma = float(sigmas[i])
            pred = guided_velocity(lambda c: model(latents, t, c, coords).to(latents.dtype), latents, sigma, cond,
                                   guidance_scale, guidance_rescale, guidance_interval)
            latents = self.sampler.step(pred, t, latents).prev_sample
            if callback is not None:
                latents = (callback(self, i, t, {"latents": latents}) or {}).get("latents", latents)
        return latents

    @torch.no_grad()
    def sample_structure(self, cond: torch.Tensor, resolution: int = 32, num_inference_steps: int = 12, guidance_scale: float = 7.5,
                         guidance_rescale: float = 0.7, guidance_interval: Sequence[float] = (0.6, 1.0), shift: float = 5.0,
                         generator: Optional[torch.Generator] = None, latents: Optional[torch.Tensor] = None,
                         callback_on_step_end: Optional[Callable] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Conditioning tokens of one image -> (occupied voxel coordinates (N, 3) on a ``resolution``^3 grid, structure latent).

        ``latents``: starting noise (1, C, R, R, R) instead of drawing it from ``generator``.
        """
        flow = self.structure_flow
        r, device = flow.resolution, self.device
        if latents is None:
            latents = randn_tensor((1, flow.in_channels, r, r, r), generator, device, torch.float32)
        tokens = latents.to(device, torch.float32).flatten(2).transpose(1, 2)
        g = torch.arange(r, device=device)
        coords = torch.stack(torch.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
        with self.on_device(flow) as model:
            tokens = self._sample(model, tokens, cond, coords, num_inference_steps, guidance_scale, guidance_rescale,
                                  guidance_interval, shift, callback_on_step_end)
        latents = tokens.transpose(1, 2).reshape(1, flow.in_channels, r, r, r)
        with self.on_device(self.structure_decoder) as decoder:
            occupied = decoder(latents) > 0
        ratio = occupied.shape[-1] // resolution
        if ratio > 1:  # a coarse voxel is occupied when any of its fine voxels is
            occupied = F.max_pool3d(occupied.float(), ratio, ratio) > 0.5
        return occupied[0, 0].nonzero().int(), latents
