"""Flow-matching samplers with the diffusers scheduler contract: ``set_timesteps`` then ``step``.

Convention: ``x_t = (1 - t) * x_0 + t * noise`` with t going from 1 (noise) to 0
(data), and the model predicts the velocity ``v = noise - x_0``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, Union

import torch

from ..hub.utils import ConfigMixin


@dataclass
class SamplerOutput:
    prev_sample: torch.Tensor


class FlowMatchEulerSampler(ConfigMixin):
    """First-order Euler sampler. ``shift`` > 1 spends more steps at high noise."""

    config_name = "sampler_config.json"
    order = 1

    def __init__(self, shift: float = 1.0):
        self.register_to_config(shift=shift)
        self.timesteps: Optional[torch.Tensor] = None
        self.sigmas: Optional[torch.Tensor] = None
        self._step_index = 0

    def _sigmas(self, num_inference_steps: int, device) -> torch.Tensor:
        t = torch.linspace(1.0, 0.0, num_inference_steps + 1, device=device)
        shift = self.config["shift"]
        return shift * t / (1 + (shift - 1) * t)

    def set_timesteps(self, num_inference_steps: int, device=None) -> None:
        self.sigmas = self._sigmas(num_inference_steps, device)
        self.timesteps = self.sigmas[:-1]
        self._step_index = 0

    def scale_noise(self, sample: torch.Tensor, timestep: Union[float, torch.Tensor], noise: torch.Tensor) -> torch.Tensor:
        """Forward process: noisy sample at ``timestep`` (used for training and image-to-image style starts)."""
        t = torch.as_tensor(timestep, device=sample.device, dtype=sample.dtype)
        t = t.reshape(-1, *[1] * (sample.ndim - 1)) if t.ndim else t
        return (1 - t) * sample + t * noise

    def step(self, model_output: torch.Tensor, timestep, sample: torch.Tensor, return_dict: bool = True
             ) -> Union[SamplerOutput, Tuple[torch.Tensor]]:
        """One denoising step from ``timestep`` to the next one in the schedule."""
        if self.sigmas is None:
            raise RuntimeError("call set_timesteps before step")
        dt = (self.sigmas[self._step_index + 1] - self.sigmas[self._step_index]).to(sample.dtype)
        prev = sample + dt * model_output
        self._step_index += 1
        return SamplerOutput(prev) if return_dict else (prev,)


class FlowMatchHeunSampler(FlowMatchEulerSampler):
    """Second-order Heun sampler.

    Keeps the one-``step`` contract the way diffusers' Heun scheduler does: the
    timestep list repeats every interior time, and ``step`` alternates between
    the Euler predictor and the trapezoidal corrector.
    """

    order = 2

    def set_timesteps(self, num_inference_steps: int, device=None) -> None:
        self.sigmas = self._sigmas(num_inference_steps, device)
        s = self.sigmas
        # predictor at s[i], corrector at s[i+1]; the last interval (to t=0) is plain Euler.
        self.timesteps = torch.cat([torch.stack([s[:-2], s[1:-1]], 1).reshape(-1), s[-2:-1]])
        self._step_index = 0
        self._first: Optional[Tuple[torch.Tensor, torch.Tensor]] = None

    def step(self, model_output: torch.Tensor, timestep, sample: torch.Tensor, return_dict: bool = True):
        if self.sigmas is None:
            raise RuntimeError("call set_timesteps before step")
        i = self._step_index
        if self._first is None:
            dt = (self.sigmas[i + 1] - self.sigmas[i]).to(sample.dtype)
            prev = sample + dt * model_output
            if i + 1 < len(self.sigmas) - 1:
                self._first = (model_output, sample)  # corrector comes next
            else:
                self._step_index += 1
        else:
            v0, x0 = self._first
            dt = (self.sigmas[i + 1] - self.sigmas[i]).to(sample.dtype)
            prev = x0 + dt * 0.5 * (v0 + model_output)
            self._first = None
            self._step_index += 1
        return SamplerOutput(prev) if return_dict else (prev,)
