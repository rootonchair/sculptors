"""ModelMixin: ``from_pretrained`` / ``save_pretrained`` / ``push_to_hub`` for every model.

Built on ``huggingface_hub.PyTorchModelHubMixin`` (config.json + model.safetensors,
generated model card, ``library_name: sculptors``). The mixin has none of the
diffusers loading arguments, so this class adds ``subfolder``, ``dtype`` and
``variant`` to load one component out of a pipeline repo.
"""

from __future__ import annotations

import inspect
import json
import os
from typing import Optional

import torch
import torch.nn as nn
from huggingface_hub import PyTorchModelHubMixin

from ..utils.hub_utils import HUB_KWARGS, resolve_repo


class ModelMixin(nn.Module, PyTorchModelHubMixin, library_name="sculptors", tags=["sculptors", "3d"]):
    """
    Base class of every model. A model is a `torch.nn.Module` whose `__init__` arguments are its config.

    [`ModelMixin`] loads and saves a folder holding `config.json` and `model.safetensors`, and provides the
    half-precision handling the ported models need. It builds on `huggingface_hub.PyTorchModelHubMixin`, which
    supplies `save_pretrained` and `push_to_hub`.

    Class attributes:

    - **_torso** (`Tuple[str, ...]`) -- The names of the submodules that run in half precision in the original
      model while the layers around them stay in float32. Empty for models that are cast whole.
    """

    @classmethod
    def from_pretrained(  # type: ignore[override]
        cls,
        pretrained_model_name_or_path: str,
        *,
        subfolder: Optional[str] = None,
        dtype: Optional[torch.dtype] = None,
        variant: Optional[str] = None,
        **kwargs,
    ):
        """
        Load a model from a local folder or a Hub repository.

        The config is read from `config.json`, the model is built from it, and the weights are loaded strictly: a
        missing or unexpected parameter is an error.

        Args:
            pretrained_model_name_or_path (`str` or `os.PathLike`):
                A local folder or the id of a Hub repository.
            subfolder (`str`, *optional*):
                The folder of the model inside a pipeline repository, for example `"transformer"`.
            dtype (`torch.dtype` or `str`, *optional*):
                The precision to cast the weights to, with [`~ModelMixin.cast`]. `"auto"` uses the precision the
                weights were released for when the config records one (`torso_dtype`), and float32 otherwise.
            variant (`str`, *optional*):
                Load `model.<variant>.safetensors`, for example `"fp16"`.
            revision (`str`, *optional*):
                The branch, tag or commit of the Hub repository.
            cache_dir (`str`, *optional*):
                Where Hub downloads are cached.
            token (`str` or `bool`, *optional*):
                The Hub token, needed for gated or private repositories.
            local_files_only (`bool`, *optional*):
                Only use files already in the cache.
            force_download (`bool`, *optional*):
                Download the files again even when they are cached.
            kwargs (remaining keyword arguments, *optional*):
                Config values that override the ones in `config.json`.

        Returns:
            [`ModelMixin`]: The model, in evaluation mode on the CPU.

        Raises:
            `FileNotFoundError`: If the folder has no `config.json` or no weight file of the requested variant.

        Examples:

        ```py
        >>> import sculptors as sc

        >>> transformer = sc.TripoSGTransformer.from_pretrained(folder, subfolder="transformer")
        >>> flow = sc.Trellis2FlowTransformer.from_pretrained(folder, subfolder="shape_flow_1024", dtype="auto")
        ```
        """
        hub_kwargs = {k: kwargs.pop(k) for k in list(kwargs) if k in HUB_KWARGS}
        patterns = [f"{subfolder}/*"] if subfolder else None
        root = resolve_repo(pretrained_model_name_or_path, allow_patterns=patterns, **hub_kwargs)
        folder = os.path.join(root, subfolder) if subfolder else root
        if not os.path.isfile(os.path.join(folder, "config.json")):
            raise FileNotFoundError(f"no config.json in {folder!r}")
        name = f"model.{variant}.safetensors" if variant else "model.safetensors"
        weights = os.path.join(folder, name)
        if not os.path.isfile(weights):
            raise FileNotFoundError(f"{name} not found in {folder!r}")
        from safetensors.torch import load_model

        with open(os.path.join(folder, "config.json")) as f:
            config = json.load(f)
        params = inspect.signature(cls.__init__).parameters
        model = cls(**{**{k: v for k, v in config.items() if k in params}, **kwargs})
        load_model(model, weights, strict=True)
        model.eval()
        if dtype == "auto":
            dtype = getattr(torch, config["torso_dtype"]) if config.get("torso_dtype") else None
        return model.cast(dtype) if dtype is not None else model

    # Submodules that can run in half precision while the layers around them stay in float32.
    _torso: tuple = ()
    _torso_layers: tuple = (nn.Linear, nn.modules.conv._ConvNd)

    def cast(self, dtype: torch.dtype):
        """
        Cast the weights to a dtype, the way the original model does.

        A model with a torso (see `_torso`) is cast to a half-precision dtype by casting only the linear and
        convolution layers inside the torso; the input and output layers, the norms and the embeddings stay in
        float32. Every other model, and every cast to a full-precision dtype, casts the whole model.

        Args:
            dtype (`torch.dtype`):
                The target dtype.

        Returns:
            [`ModelMixin`]: The model itself.
        """
        if not self._torso or dtype not in (torch.float16, torch.bfloat16):
            return self.to(dtype)
        self.to(torch.float32)
        for name in self._torso:
            for module in getattr(self, name).modules():
                if isinstance(module, self._torso_layers):
                    module.to(dtype)
        return self

    @property
    def torso_dtype(self) -> torch.dtype:
        """
        `torch.dtype`: The dtype the torso computes in, or the dtype of the model when it has no torso.
        """
        for name in self._torso:
            for module in getattr(self, name).modules():
                if isinstance(module, self._torso_layers):
                    return next(module.parameters()).dtype
        return self.dtype

    @property
    def device(self) -> torch.device:
        """
        `torch.device`: The device of the model's parameters.
        """

        return next(self.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        """
        `torch.dtype`: The dtype of the model's first parameter. For a model with a torso this is the dtype of its
        float32 layers; see [`~ModelMixin.torso_dtype`].
        """

        return next(self.parameters()).dtype

    def num_parameters(self) -> int:
        """
        Returns:
            `int`: The number of parameters of the model.
        """

        return sum(p.numel() for p in self.parameters())
