"""ConfigMixin: the JSON config of models, schedulers and processors, with ``save_pretrained`` / ``from_pretrained``."""

from __future__ import annotations

import functools
import inspect
import json
import os
from typing import Any, Dict, Optional

from .utils.hub_utils import HUB_KWARGS, library_version, resolve_repo


class FrozenDict(dict):
    """
    The `config` of an object: a dict that cannot be changed, whose entries can also be read as attributes.

    Examples:

    ```py
    >>> scheduler.config.shift, scheduler.config["shift"]
    ```
    """

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as e:
            raise AttributeError(name) from e

    def _frozen(self, *args, **kwargs):
        raise TypeError("a config cannot be changed; build a new object with from_config(config, name=value)")

    def __reduce__(self):  # copies and pickles rebuild the dict in one go
        return (type(self), (dict(self),))

    __setitem__ = __delitem__ = __setattr__ = __delattr__ = _frozen
    update = pop = popitem = clear = setdefault = _frozen


def register_to_config(init):
    """
    Decorator for the `__init__` of a [`ConfigMixin`] class: records the arguments of the call, defaults included,
    as the `config` of the object. Arguments whose name starts with an underscore are left out.

    Examples:

    ```py
    >>> class MyScheduler(SchedulerMixin, ConfigMixin):
    ...     @register_to_config
    ...     def __init__(self, shift: float = 1.0): ...

    >>> MyScheduler(shift=3.0).config
    {'shift': 3.0}
    ```
    """
    signature = inspect.signature(init)

    @functools.wraps(init)
    def wrapper(self, *args, **kwargs):
        if not isinstance(self, ConfigMixin):
            raise TypeError(f"@register_to_config is for ConfigMixin classes, and {type(self).__name__} is not one")
        bound = signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        config = {}
        for name, value in list(bound.arguments.items())[1:]:
            kind = signature.parameters[name].kind
            if kind is inspect.Parameter.VAR_KEYWORD:
                config.update(value)
            elif kind is not inspect.Parameter.VAR_POSITIONAL:
                config[name] = value
        # Only the class being built registers: a subclass calling super().__init__ keeps its own config.
        if "config" not in self.__dict__:
            self.register_to_config(**{k: v for k, v in config.items() if not k.startswith("_")})
        init(self, *args, **kwargs)

    wrapper._registers_config = True
    return wrapper


class ConfigMixin:
    """
    Base class of everything that has a config: models, schedulers and processors.

    The config is the set of `__init__` arguments, recorded by decorating `__init__` with [`register_to_config`]
    and available as the `config` attribute. It is stored in one JSON file whose name is the class attribute
    `config_name`, with the class name and the library version.
    """

    config_name = "config.json"

    def register_to_config(self, **kwargs) -> None:
        """
        Store the config of the object, available afterwards as `config`. The [`register_to_config`] decorator
        calls it with the `__init__` arguments.

        Args:
            kwargs (keyword arguments):
                The `__init__` arguments to record. A tuple is stored as a list, as it is saved.
        """
        object.__setattr__(self, "config", FrozenDict({k: list(v) if isinstance(v, tuple) else v for k, v in kwargs.items()}))

    def save_config(self, save_directory: str) -> None:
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

    def save_pretrained(self, save_directory: str) -> None:
        """
        Save the object to `save_directory`, from where [`~ConfigMixin.from_pretrained`] loads it. For an object
        without weights that is its config.

        Args:
            save_directory (`str`):
                The folder to write to. It is created if needed.
        """
        self.save_config(save_directory)

    @classmethod
    def load_config(cls, pretrained_model_name_or_path: str, subfolder: Optional[str] = None, **hub_kwargs) -> Dict[str, Any]:
        """
        Read a config from a local folder or a Hub repository.

        Args:
            pretrained_model_name_or_path (`str` or `os.PathLike`):
                A local folder or the id of a Hub repository.
            subfolder (`str`, *optional*):
                The folder of the component inside a pipeline repository.
            hub_kwargs (keyword arguments, *optional*):
                `revision`, `cache_dir`, `token`, `local_files_only`, `force_download`.

        Returns:
            `Dict[str, Any]`: The config, as stored.
        """
        pattern = f"{subfolder}/{cls.config_name}" if subfolder else cls.config_name
        root = resolve_repo(pretrained_model_name_or_path, allow_patterns=[pattern], **hub_kwargs)
        path = os.path.join(root, pattern)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{pattern} not found in {str(pretrained_model_name_or_path)!r}")
        with open(path) as f:
            return json.load(f)

    @classmethod
    def from_config(cls, config: Dict[str, Any], **overrides):
        """
        Build an object from a config.

        Args:
            config (`Dict[str, Any]`):
                The config. Entries that are not arguments of `__init__` are ignored with a warning, except the
                private ones whose names start with `_`.
            overrides (keyword arguments, *optional*):
                Values that replace the ones in `config`.

        Returns:
            An instance of the class.
        """
        params = inspect.signature(cls.__init__).parameters
        takes_any = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
        unused = sorted(k for k in config if k not in params and not k.startswith("_"))
        if unused and not takes_any:
            from .utils import logging

            logging.get_logger(__name__).warning(f"{cls.__name__}: the config has entries it does not take, ignored: {unused}")
        kwargs = {k: v for k, v in config.items() if k in params}
        kwargs.update(overrides)
        return cls(**kwargs)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str, subfolder: Optional[str] = None, **kwargs):
        """
        Load an object from the config in a local folder or a Hub repository.

        Args:
            pretrained_model_name_or_path (`str` or `os.PathLike`):
                A local folder or the id of a Hub repository.
            subfolder (`str`, *optional*):
                The folder of the component inside a pipeline repository.
            kwargs (keyword arguments, *optional*):
                Hub arguments, and config values to override.

        Returns:
            An instance of the class.

        Examples:

        ```py
        >>> scheduler = sc.FlowMatchEulerScheduler.from_pretrained(folder, subfolder="scheduler")
        >>> heun = sc.FlowMatchHeunScheduler.from_config(scheduler.config)
        ```
        """
        hub_kwargs = {k: kwargs.pop(k) for k in list(kwargs) if k in HUB_KWARGS}
        return cls.from_config(cls.load_config(pretrained_model_name_or_path, subfolder, **hub_kwargs), **kwargs)
