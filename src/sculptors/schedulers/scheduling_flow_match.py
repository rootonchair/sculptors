"""Flow-matching schedulers with the diffusers scheduler contract: ``set_timesteps`` then ``step``.

Convention: ``x_t = (1 - t) * x_0 + t * noise`` with t going from 1 (noise) to 0
(data), and the model predicts the velocity ``v = noise - x_0``.

Two config switches cover models trained with another convention:
``prediction="data_minus_noise"`` for models that predict ``x_0 - noise``, and
``timestep_scale`` for models that take ``t * 1000`` as their timestep.
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

import torch

from ..configuration_utils import ConfigMixin, register_to_config
from .scheduling_utils import SchedulerMixin, SchedulerOutput


class FlowMatchEulerScheduler(SchedulerMixin, ConfigMixin):
    """
    Euler scheduler for flow-matching models. It has the scheduler interface of 🤗 Diffusers: `set_timesteps`,
    then one `step` per timestep.

    The convention is `x_t = (1 - t) * x_0 + t * noise`, with `t` going from 1 (noise) to 0 (data), and a model
    that predicts the velocity `noise - x_0`.

    Args:
        shift (`float`, *optional*, defaults to 1.0):
            The timestep shift. Above 1 it spends more of the steps at high noise.
        timestep_scale (`float`, *optional*, defaults to 1.0):
            The factor between `t` and the timestep the model is called with: 1000 for models that take
            `t * 1000`.
        prediction (`str`, *optional*, defaults to `"velocity"`):
            What the model predicts: `"velocity"` (`noise - x_0`) or `"data_minus_noise"` (`x_0 - noise`).

    Examples:

    ```py
    >>> scheduler = sc.FlowMatchEulerScheduler(shift=3.0, timestep_scale=1000.0)
    >>> scheduler.set_timesteps(12, device="cuda")
    >>> for t in scheduler.timesteps:
    ...     latents = scheduler.step(model(latents, t, cond), t, latents).prev_sample
    ```
    """

    order = 1

    @register_to_config
    def __init__(self, shift: float = 1.0, timestep_scale: float = 1.0, prediction: str = "velocity"):
        if prediction not in ("velocity", "data_minus_noise"):
            raise ValueError(f"unknown prediction {prediction!r}")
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
        """
        Set the schedule of a run. Afterwards `timesteps` holds the values the model is called with, in order: the
        noise levels times `timestep_scale`.

        The schedule is computed in float64 on the CPU and then cast, so it is the same on every device.

        Args:
            num_inference_steps (`int`):
                The number of denoising steps.
            device (`str` or `torch.device`, *optional*):
                The device the timesteps are moved to.
            shift (`float`, *optional*):
                A timestep shift for this run, in place of the configured one. Pipelines whose stages use
                different shifts pass it here.
        """
        self.sigmas = self._sigmas(num_inference_steps, device, shift)
        self.timesteps = self.sigmas[:-1] * self.config["timestep_scale"]
        self._step_index = 0

    def scale_noise(self, sample: torch.Tensor, timestep: Union[float, torch.Tensor], noise: torch.Tensor) -> torch.Tensor:
        """
        The forward process: mix a clean sample with noise at a timestep.

        Args:
            sample (`torch.Tensor`):
                The clean sample.
            timestep (`float` or `torch.Tensor`):
                The timestep, on the model's scale. One value, or one per sample.
            noise (`torch.Tensor`):
                Gaussian noise of the shape of `sample`.

        Returns:
            `torch.Tensor`: `(1 - t) * sample + t * noise`.
        """
        t = torch.as_tensor(timestep, device=sample.device, dtype=sample.dtype) / self.config["timestep_scale"]
        t = t.reshape(-1, *[1] * (sample.ndim - 1)) if t.ndim else t
        return (1 - t) * sample + t * noise

    def step(self, model_output: torch.Tensor, timestep, sample: torch.Tensor, return_dict: bool = True
             ) -> Union[SchedulerOutput, Tuple[torch.Tensor]]:
        """
        Take one denoising step, from the current timestep of the schedule to the next.

        The steps must be taken in the order of `timesteps`. The update is computed in float32 and returned in the
        dtype of `sample`, because half precision loses small steps.

        Args:
            model_output (`torch.Tensor`):
                The prediction of the model at `timestep`.
            timestep (`float` or `torch.Tensor`):
                The current timestep. It is not used: the scheduler keeps its own position in the schedule.
            sample (`torch.Tensor`):
                The current sample.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return a [`SchedulerOutput`] or a tuple.

        Returns:
            [`SchedulerOutput`] or `tuple`: The sample at the next timestep, as `prev_sample` or
            as the only element of a tuple.
        """
        if self.sigmas is None:
            raise RuntimeError("call set_timesteps before step")
        prev = self._advance(sample, self._dt(self._step_index), model_output)
        self._step_index += 1
        return SchedulerOutput(prev) if return_dict else (prev,)


class FlowMatchHeunScheduler(FlowMatchEulerScheduler):
    """
    Heun scheduler for flow-matching models: second order, with two model calls per step.

    It keeps the one-`step`-per-timestep interface the way the Heun scheduler of 🤗 Diffusers does: `timesteps`
    repeats every interior time, and `step` alternates between the Euler predictor and the trapezoidal
    corrector. A loop over `timesteps` therefore needs no change to use it.

    Args:
        shift (`float`, *optional*, defaults to 1.0):
            The timestep shift. Above 1 it spends more of the steps at high noise.
        timestep_scale (`float`, *optional*, defaults to 1.0):
            The factor between `t` and the timestep the model is called with.
        prediction (`str`, *optional*, defaults to `"velocity"`):
            What the model predicts: `"velocity"` or `"data_minus_noise"`.
    """

    order = 2

    def set_timesteps(self, num_inference_steps: int, device=None, shift: Optional[float] = None) -> None:
        """
        Set the schedule of a run. `timesteps` then has `2 * num_inference_steps - 1` entries: a predictor and a
        corrector evaluation for every step but the last, which is a plain Euler step.

        Args:
            num_inference_steps (`int`):
                The number of denoising steps.
            device (`str` or `torch.device`, *optional*):
                The device the timesteps are moved to.
            shift (`float`, *optional*):
                A timestep shift for this run, in place of the configured one.
        """

        self.sigmas = self._sigmas(num_inference_steps, device, shift)
        s = self.sigmas
        # predictor at s[i], corrector at s[i+1]; the last interval (to t=0) is plain Euler.
        self.timesteps = torch.cat([torch.stack([s[:-2], s[1:-1]], 1).reshape(-1), s[-2:-1]]) * self.config["timestep_scale"]
        self._step_index = 0
        self._first: Optional[Tuple[torch.Tensor, torch.Tensor]] = None

    def step(self, model_output: torch.Tensor, timestep, sample: torch.Tensor, return_dict: bool = True):
        """
        Take one predictor or corrector evaluation of the schedule.

        Args:
            model_output (`torch.Tensor`):
                The prediction of the model at `timestep`.
            timestep (`float` or `torch.Tensor`):
                The current timestep. It is not used: the scheduler keeps its own position in the schedule.
            sample (`torch.Tensor`):
                The current sample.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return a [`SchedulerOutput`] or a tuple.

        Returns:
            [`SchedulerOutput`] or `tuple`: The sample to call the model with next.
        """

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
        return SchedulerOutput(prev) if return_dict else (prev,)


def is_stock_euler(scheduler, shift: Optional[float] = None) -> bool:
    """
    Whether a pipeline may take its original's own Euler steps for this scheduler: a [`FlowMatchEulerScheduler`]
    predicting the velocity, with the given `shift` when one is required. Pipelines reproduce their original's
    float arithmetic in that case only; with any other scheduler, or other settings, they step through the
    scheduler's `set_timesteps` and `step`.

    Args:
        scheduler (`SchedulerMixin`):
            The scheduler of a pipeline.
        shift (`float`, *optional*):
            The shift the original's schedule has, when the pipeline reads it from the scheduler's config.

    Returns:
        `bool`
    """
    return (type(scheduler) is FlowMatchEulerScheduler and scheduler.config["prediction"] == "velocity"
            and (shift is None or scheduler.config["shift"] == shift))
