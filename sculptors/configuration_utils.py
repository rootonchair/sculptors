"""ConfigMixin: the JSON config of samplers and processors, with ``save_pretrained`` / ``from_pretrained``."""

from __future__ import annotations

import inspect
import json
import os
from typing import Any, Dict, Optional

from .utils.hub_utils import HUB_KWARGS, library_version, resolve_repo


class ConfigMixin:
    """JSON-config objects (samplers, processors): ``save_pretrained`` / ``from_pretrained``.

    Subclasses call ``self.register_to_config(**locals-like kwargs)`` in ``__init__``
    and set ``config_name``.
    """

    config_name = "config.json"

    def register_to_config(self, **kwargs) -> None:
        self.config: Dict[str, Any] = dict(kwargs)

    def save_pretrained(self, save_directory: str) -> None:
        os.makedirs(save_directory, exist_ok=True)
        data = {"_class_name": type(self).__name__, "_sculptors_version": library_version(), **self.config}
        with open(os.path.join(save_directory, self.config_name), "w") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load_config(cls, repo: str, subfolder: Optional[str] = None, **hub_kwargs) -> Dict[str, Any]:
        pattern = f"{subfolder}/{cls.config_name}" if subfolder else cls.config_name
        root = resolve_repo(repo, allow_patterns=[pattern], **hub_kwargs)
        path = os.path.join(root, pattern)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{pattern} not found in {repo!r}")
        with open(path) as f:
            return json.load(f)

    @classmethod
    def from_config(cls, config: Dict[str, Any], **overrides):
        params = inspect.signature(cls.__init__).parameters
        kwargs = {k: v for k, v in config.items() if k in params}
        kwargs.update(overrides)
        return cls(**kwargs)

    @classmethod
    def from_pretrained(cls, repo: str, subfolder: Optional[str] = None, **kwargs):
        hub_kwargs = {k: kwargs.pop(k) for k in list(kwargs) if k in HUB_KWARGS}
        return cls.from_config(cls.load_config(repo, subfolder, **hub_kwargs), **kwargs)
