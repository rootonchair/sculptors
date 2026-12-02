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
        """Load a model from a local folder or a Hub repo.

        ``subfolder``: the component folder inside a pipeline repo.
        ``variant``: load ``model.<variant>.safetensors`` (e.g. ``"fp16"``).
        ``dtype``: cast the loaded weights. ``"auto"`` uses the precision the weights were released
        for when the config records one (``torso_dtype``) and leaves the model in float32 otherwise.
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
        """Cast the weights. A model with a torso casts only the linear and convolution layers inside it to a
        half-precision ``dtype``, as its original code does; everything else, and every other model, is cast whole."""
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
        """The dtype the torso computes in; the model's dtype when it has no torso."""
        for name in self._torso:
            for module in getattr(self, name).modules():
                if isinstance(module, self._torso_layers):
                    return next(module.parameters()).dtype
        return self.dtype

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.parameters()).dtype

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
