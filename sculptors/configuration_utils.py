"""ConfigMixin: the JSON config of samplers and processors, with ``save_pretrained`` / ``from_pretrained``."""

from __future__ import annotations

import inspect
import json
import os
from typing import Any, Dict, Optional

from .utils.hub_utils import HUB_KWARGS, library_version, resolve_repo


class ConfigMixin:
    """
    Base class of the components that are a config and no weights: samplers and processors.

    The config is the set of `__init__` arguments, stored in one JSON file whose name is the class attribute
    `config_name`. Subclasses call [`~ConfigMixin.register_to_config`] in `__init__`.
    """

    config_name = "config.json"

    def register_to_config(self, **kwargs) -> None:
        """
        Store the config of the object, available afterwards as the `config` dict. Called in `__init__`.

        Args:
            kwargs (keyword arguments):
                The `__init__` arguments to record.
        """

        self.config: Dict[str, Any] = dict(kwargs)

    def save_pretrained(self, save_directory: str) -> None:
        """
        Write the config to `save_directory`, with the class name and the library version.

        Args:
            save_directory (`str`):
                The folder to write to. It is created if needed.
        """

        os.makedirs(save_directory, exist_ok=True)
        data = {"_class_name": type(self).__name__, "_sculptors_version": library_version(), **self.config}
        with open(os.path.join(save_directory, self.config_name), "w") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load_config(cls, repo: str, subfolder: Optional[str] = None, **hub_kwargs) -> Dict[str, Any]:
        """
        Read a config from a local folder or a Hub repository.

        Args:
            repo (`str`):
                A local folder or the id of a Hub repository.
            subfolder (`str`, *optional*):
                The folder of the component inside a pipeline repository.
            hub_kwargs (keyword arguments, *optional*):
                `revision`, `cache_dir`, `token`, `local_files_only`, `force_download`.

        Returns:
            `Dict[str, Any]`: The config.
        """

        pattern = f"{subfolder}/{cls.config_name}" if subfolder else cls.config_name
        root = resolve_repo(repo, allow_patterns=[pattern], **hub_kwargs)
        path = os.path.join(root, pattern)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{pattern} not found in {repo!r}")
        with open(path) as f:
            return json.load(f)

    @classmethod
    def from_config(cls, config: Dict[str, Any], **overrides):
        """
        Build an object from a config.

        Args:
            config (`Dict[str, Any]`):
                The config. Entries that are not arguments of `__init__` are ignored.
            overrides (keyword arguments, *optional*):
                Values that replace the ones in `config`.

        Returns:
            An instance of the class.
        """

        params = inspect.signature(cls.__init__).parameters
        kwargs = {k: v for k, v in config.items() if k in params}
        kwargs.update(overrides)
        return cls(**kwargs)

    @classmethod
    def from_pretrained(cls, repo: str, subfolder: Optional[str] = None, **kwargs):
        """
        Load an object from the config in a local folder or a Hub repository.

        Args:
            repo (`str`):
                A local folder or the id of a Hub repository.
            subfolder (`str`, *optional*):
                The folder of the component inside a pipeline repository.
            kwargs (keyword arguments, *optional*):
                Hub arguments, and config values to override.

        Returns:
            An instance of the class.

        Examples:

        ```py
        >>> sampler = sc.FlowMatchEulerSampler.from_pretrained(folder, subfolder="sampler")
        >>> heun = sc.FlowMatchHeunSampler.from_config(sampler.config)
        ```
        """

        hub_kwargs = {k: kwargs.pop(k) for k in list(kwargs) if k in HUB_KWARGS}
        return cls.from_config(cls.load_config(repo, subfolder, **hub_kwargs), **kwargs)
