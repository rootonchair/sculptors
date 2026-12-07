"""SchedulerMixin: the interface every scheduler has, and the output of a step."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, Union

import torch

from ..utils.outputs import BaseOutput


@dataclass
class SchedulerOutput(BaseOutput):
    """
    Output of a scheduler's `step`.

    Args:
        prev_sample (`torch.Tensor`):
            The sample at the next, less noisy timestep. Pass it to the model as the next input.
    """

    prev_sample: torch.Tensor


class SchedulerMixin:
    """
    Base class of every scheduler, as `SchedulerMixin` is in 🤗 Diffusers.

    A scheduler drives a denoising loop. It defines the interface the pipelines rely on: [`~SchedulerMixin.set_timesteps`]
    once per run, then one [`~SchedulerMixin.step`] per entry of `timesteps`. A scheduler is also a
    [`ConfigMixin`]: it holds a config and no weights, saved as `scheduler_config.json`, so schedulers with the
    same config arguments can be swapped with `from_config`.

    Class attributes:

    - **config_name** (`str`) -- The file the config is saved to, `scheduler_config.json`.
    - **order** (`int`) -- The order of the method. `timesteps` holds `order` model calls per step, except for the
      last step.

    Attributes set by [`~SchedulerMixin.set_timesteps`]:

    - **timesteps** (`torch.Tensor`) -- The values the model is called with, in order.
    - **sigmas** (`torch.Tensor`) -- The noise levels of the run, from 1 to 0.

    Examples:

    ```py
    >>> import sculptors as sc

    >>> scheduler = sc.FlowMatchEulerScheduler.from_pretrained(folder, subfolder="scheduler")
    >>> heun = sc.FlowMatchHeunScheduler.from_config(scheduler.config)  # another scheduler, same config
    ```
    """

    config_name = "scheduler_config.json"
    order = 1
    timesteps: Optional[torch.Tensor] = None
    sigmas: Optional[torch.Tensor] = None

    def set_timesteps(self, num_inference_steps: int, device: Union[str, torch.device, None] = None, **kwargs) -> None:
        """
        Set the schedule of a run. Afterwards `timesteps` holds the values the model is called with, in order.

        Args:
            num_inference_steps (`int`):
                The number of denoising steps.
            device (`str` or `torch.device`, *optional*):
                The device the timesteps are moved to.
            kwargs (keyword arguments, *optional*):
                Settings of the scheduler for this run, described in its own `set_timesteps`.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement set_timesteps")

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
            `torch.Tensor`: The noisy sample.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement scale_noise")

    def step(self, model_output: torch.Tensor, timestep: Union[float, torch.Tensor], sample: torch.Tensor,
             return_dict: bool = True) -> Union[SchedulerOutput, Tuple[torch.Tensor]]:
        """
        Take one step of the schedule, from the current entry of `timesteps` to the next.

        Args:
            model_output (`torch.Tensor`):
                The prediction of the model at `timestep`.
            timestep (`float` or `torch.Tensor`):
                The current timestep.
            sample (`torch.Tensor`):
                The current sample.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return a [`SchedulerOutput`] instead of a plain tuple.

        Returns:
            [`SchedulerOutput`] or `tuple`: The sample to call the model with next, as `prev_sample` or as the only
            element of a tuple.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement step")
