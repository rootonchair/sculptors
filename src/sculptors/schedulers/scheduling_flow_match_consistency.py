"""The few-step schedule of the consistency-distilled flow models of Hunyuan3D 2.0 (the turbo models): Euler steps
on a fixed grid of `pcm_timesteps` levels, as ``ConsistencyFlowMatchEulerDiscreteScheduler`` in ``hy3dgen``."""

from __future__ import annotations

from typing import Tuple, Union

import numpy as np
import torch

from ..configuration_utils import ConfigMixin, register_to_config
from .scheduling_utils import SchedulerMixin, SchedulerOutput


class FlowMatchConsistencyScheduler(SchedulerMixin, ConfigMixin):
    """
    Euler scheduler for flow models distilled for few steps: the steps are taken from a fixed grid of
    `pcm_timesteps` noise levels, evenly spaced over `num_train_timesteps`.

    The convention is the library's: `x_t = (1 - t) * x_0 + t * noise`, `t` from 1 (noise) to 0 (data), a model that
    predicts `noise - x_0`. [`~FlowMatchConsistencyScheduler.data_levels`] gives the grid as the original writes it
    (`1 - t`, from 0 to 1), for pipelines that reproduce its arithmetic.

    Args:
        num_train_timesteps (`int`, *optional*, defaults to 1000):
            The number of training timesteps.
        pcm_timesteps (`int`, *optional*, defaults to 50):
            The number of levels of the grid (100 for the Hunyuan3D 2.0 turbo models).
    """

    order = 1

    @register_to_config
    def __init__(self, num_train_timesteps: int = 1000, pcm_timesteps: int = 50):
        self.timesteps = None
        self.sigmas = None
        self._step_index = 0

    def data_levels(self, num_inference_steps: int) -> torch.Tensor:
        """
        The original's schedule: `num_inference_steps` levels of the grid, from 0 (noise) towards 1 (data), and a
        final 1, in float32.

        Returns:
            `torch.Tensor` of shape `(num_inference_steps + 1,)`.
        """
        n, pcm = self.config["num_train_timesteps"], self.config["pcm_timesteps"]
        grid = np.linspace(0, 1, n)
        euler = np.asarray([0] + ((np.arange(1, pcm) * (n // pcm)).round().astype(np.int64) - 1).tolist())
        levels = torch.from_numpy(grid[euler].copy()).to(torch.float32)
        indices = torch.from_numpy(np.floor(np.linspace(0, pcm, num=num_inference_steps, endpoint=False)).astype(np.int64))
        return torch.cat([levels[indices], torch.ones(1)])

    def set_timesteps(self, num_inference_steps: int, device=None) -> None:
        """
        Set the schedule of a run: `timesteps` (noise levels times `num_train_timesteps`) and `sigmas`, the levels
        from 1 to 0 in the library's convention.

        Args:
            num_inference_steps (`int`):
                The number of steps, at most `pcm_timesteps`.
            device (`str` or `torch.device`, *optional*):
                The device of the schedule.
        """
        self.sigmas = (1 - self.data_levels(num_inference_steps)).to(device)
        self.timesteps = self.sigmas[:-1] * self.config["num_train_timesteps"]
        self._step_index = 0

    def step(self, model_output: torch.Tensor, timestep, sample: torch.Tensor, return_dict: bool = True
             ) -> Union[SchedulerOutput, Tuple[torch.Tensor]]:
        """
        Take one Euler step to the next level, in float32, returned in the dtype of `model_output`.

        Args:
            model_output (`torch.Tensor`):
                The predicted velocity `noise - x_0`.
            timestep (`float` or `torch.Tensor`):
                The current timestep; the scheduler keeps its own position.
            sample (`torch.Tensor`):
                The current sample.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return a [`SchedulerOutput`] or a tuple.

        Returns:
            [`SchedulerOutput`] or `tuple`: The sample at the next level.
        """
        if self.sigmas is None:
            raise RuntimeError("call set_timesteps first")
        dt = self.sigmas[self._step_index + 1] - self.sigmas[self._step_index]
        prev = (sample.float() + dt * model_output.float()).to(model_output.dtype)
        self._step_index += 1
        return SchedulerOutput(prev_sample=prev) if return_dict else (prev,)
