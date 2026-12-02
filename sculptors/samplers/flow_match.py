"""Flow-matching samplers with the diffusers scheduler contract: ``set_timesteps`` then ``step``.

Convention: ``x_t = (1 - t) * x_0 + t * noise`` with t going from 1 (noise) to 0
(data), and the model predicts the velocity ``v = noise - x_0``.

Two config switches cover models trained with another convention:
``prediction="data_minus_noise"`` for models that predict ``x_0 - noise``, and
``timestep_scale`` for models that take ``t * 1000`` as their timestep.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, Union

import torch

from ..configuration_utils import ConfigMixin


@dataclass
class SamplerOutput:
    prev_sample: torch.Tensor


class FlowMatchEulerSampler(ConfigMixin):
    """First-order Euler sampler. ``shift`` > 1 spends more steps at high noise."""

    config_name = "sampler_config.json"
    order = 1

    def __init__(self, shift: float = 1.0, timestep_scale: float = 1.0, prediction: str = "velocity"):
        if prediction not in ("velocity", "data_minus_noise"):
            raise ValueError(f"unknown prediction {prediction!r}")
        self.register_to_config(shift=shift, timestep_scale=timestep_scale, prediction=prediction)
        self.timesteps: Optional[torch.Tensor] = None
        self.sigmas: Optional[torch.Tensor] = None
        self._step_index = 0

    def _sigmas(self, num_inference_steps: int, device, shift: Optional[float] = None) -> torch.Tensor:
        # float64 on the CPU, then cast: the schedule is then the same on every device.
        t = torch.linspace(1.0, 0.0, num_inference_steps + 1, dtype=torch.float64)
        shift = self.config["shift"] if shift is None else shift
        return (shift * t / (1 + (shift - 1) * t)).float().to(device)

    def _dt(self, index: int) -> torch.Tensor:
        """Signed step from ``sigmas[index]`` to the next sigma, for the configured prediction."""
        dt = self.sigmas[index + 1] - self.sigmas[index]
        return dt if self.config["prediction"] == "velocity" else -dt

    @staticmethod
    def _advance(sample: torch.Tensor, dt: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
        """``sample + dt * direction`` in float32, returned in the sample's dtype (half precision loses small steps)."""
        return (sample.float() + dt * direction.float()).to(sample.dtype)

    def set_timesteps(self, num_inference_steps: int, device=None, shift: Optional[float] = None) -> None:
        """``timesteps`` are what the model is called with: the sigmas times ``timestep_scale``.

        ``shift`` overrides the configured one for this run (pipelines whose stages use different shifts).
        """
        self.sigmas = self._sigmas(num_inference_steps, device, shift)
        self.timesteps = self.sigmas[:-1] * self.config["timestep_scale"]
        self._step_index = 0

    def scale_noise(self, sample: torch.Tensor, timestep: Union[float, torch.Tensor], noise: torch.Tensor) -> torch.Tensor:
        """Forward process: noisy sample at ``timestep`` (used for training and image-to-image style starts)."""
        t = torch.as_tensor(timestep, device=sample.device, dtype=sample.dtype) / self.config["timestep_scale"]
        t = t.reshape(-1, *[1] * (sample.ndim - 1)) if t.ndim else t
        return (1 - t) * sample + t * noise

    def step(self, model_output: torch.Tensor, timestep, sample: torch.Tensor, return_dict: bool = True
             ) -> Union[SamplerOutput, Tuple[torch.Tensor]]:
        """One denoising step from ``timestep`` to the next one in the schedule."""
        if self.sigmas is None:
            raise RuntimeError("call set_timesteps before step")
        prev = self._advance(sample, self._dt(self._step_index), model_output)
        self._step_index += 1
        return SamplerOutput(prev) if return_dict else (prev,)


class FlowMatchHeunSampler(FlowMatchEulerSampler):
    """Second-order Heun sampler.

    Keeps the one-``step`` contract the way diffusers' Heun scheduler does: the
    timestep list repeats every interior time, and ``step`` alternates between
    the Euler predictor and the trapezoidal corrector.
    """

    order = 2

    def set_timesteps(self, num_inference_steps: int, device=None, shift: Optional[float] = None) -> None:
        self.sigmas = self._sigmas(num_inference_steps, device, shift)
        s = self.sigmas
        # predictor at s[i], corrector at s[i+1]; the last interval (to t=0) is plain Euler.
        self.timesteps = torch.cat([torch.stack([s[:-2], s[1:-1]], 1).reshape(-1), s[-2:-1]]) * self.config["timestep_scale"]
        self._step_index = 0
        self._first: Optional[Tuple[torch.Tensor, torch.Tensor]] = None

    def step(self, model_output: torch.Tensor, timestep, sample: torch.Tensor, return_dict: bool = True):
        if self.sigmas is None:
            raise RuntimeError("call set_timesteps before step")
        i = self._step_index
        dt = self._dt(i)
        if self._first is None:
            prev = self._advance(sample, dt, model_output)
            if i + 1 < len(self.sigmas) - 1:
                self._first = (model_output, sample)  # corrector comes next
            else:
                self._step_index += 1
        else:
            v0, x0 = self._first
            prev = self._advance(x0, dt, 0.5 * (v0.float() + model_output.float()))
            self._first = None
            self._step_index += 1
        return SamplerOutput(prev) if return_dict else (prev,)
