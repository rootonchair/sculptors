"""ModelMixin: ``from_pretrained`` / ``save_pretrained`` for every model.

A model folder holds ``config.json`` (the ``__init__`` arguments, written by ``ConfigMixin``) and
``model.safetensors``. ``from_pretrained`` takes ``subfolder``, ``dtype`` and ``variant`` to load one component
out of a pipeline repo.
"""

from __future__ import annotations

import os
from typing import Optional, Union

import torch
import torch.nn as nn

from ..configuration_utils import ConfigMixin
from ..utils.hub_utils import HUB_KWARGS, resolve_repo


class ModelMixin(nn.Module, ConfigMixin):
    """
    Base class of every model. A model is a `torch.nn.Module` with a config: its `__init__` is decorated with
    [`register_to_config`], and its arguments are available as `model.config`.

    [`ModelMixin`] loads and saves a folder holding `config.json` and `model.safetensors`, and provides the
    half-precision handling the ported models need.

    A model returns an output object, a subclass of [`BaseOutput`], from `forward` and from `encode` and `decode`
    when it has them. Each of these takes `return_dict`; with `return_dict=False` it returns a plain tuple.

    Class attributes:

    - **config_name** (`str`) -- The file the config is saved to, `config.json`.
    - **_torso** (`Tuple[str, ...]`) -- The names of the submodules that run in half precision in the original
      model while the layers around them stay in float32. Empty for models that are cast whole.

    Examples:

    ```py
    >>> import sculptors as sc

    >>> transformer = sc.TripoSGTransformer.from_pretrained(folder, subfolder="transformer")
    >>> transformer.config.num_layers
    >>> transformer.save_pretrained("my_transformer")
    ```
    """

    config_name = "config.json"

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if "__init__" in vars(cls) and not getattr(cls.__init__, "_registers_config", False):
            raise TypeError(f"decorate {cls.__name__}.__init__ with @register_to_config: a model's arguments are its config")

    def save_pretrained(self, save_directory: str, variant: Optional[str] = None) -> None:
        """
        Save the model to a folder: its config as `config.json` and its weights as `model.safetensors`.

        Args:
            save_directory (`str`):
                The folder to write to. It is created if needed.
            variant (`str`, *optional*):
                Write the weights as `model.<variant>.safetensors`, for example `"fp16"`.
        """
        from safetensors.torch import save_model

        self.save_config(save_directory)
        save_model(self, os.path.join(save_directory, f"model.{variant}.safetensors" if variant else "model.safetensors"))

    @classmethod
    def from_pretrained(  # type: ignore[override]
        cls,
        pretrained_model_name_or_path: str,
        *,
        subfolder: Optional[str] = None,
        dtype: Union[torch.dtype, str, None] = "auto",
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
            dtype (`torch.dtype` or `str`, *optional*, defaults to `"auto"`):
                The precision to cast the weights to, with [`~ModelMixin.cast`]. `"auto"` uses the precision the
                authors run the model in when the config records one (`torso_dtype`), and float32 otherwise.
                `None` or `torch.float32` loads float32.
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
        >>> flow = sc.Trellis2FlowTransformer.from_pretrained(folder, subfolder="shape_transformer_1024", dtype="auto")
        ```
        """
        hub_kwargs = {k: kwargs.pop(k) for k in list(kwargs) if k in HUB_KWARGS}
        patterns = [f"{subfolder}/*"] if subfolder else None
        root = resolve_repo(pretrained_model_name_or_path, allow_patterns=patterns, **hub_kwargs)
        folder = os.path.join(root, subfolder) if subfolder else root
        name = f"model.{variant}.safetensors" if variant else "model.safetensors"
        weights = os.path.join(folder, name)
        if not os.path.isfile(weights):
            raise FileNotFoundError(f"{name} not found in {folder!r}")
        from safetensors.torch import load_model

        config = cls.load_config(folder)
        model = cls.from_config(config, **kwargs)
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
