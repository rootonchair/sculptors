"""Processor base classes: a model's preprocessing as one loadable object."""

from __future__ import annotations

import json
import os
from typing import Optional

from ..configuration_utils import ConfigMixin
from ..utils.hub_utils import HUB_KWARGS, resolve_repo


class BatchFeature(dict):
    """Dict with attribute access, as returned by every processor."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as e:
            raise AttributeError(name) from e

    def to(self, *args, **kwargs) -> "BatchFeature":
        return BatchFeature({k: v.to(*args, **kwargs) if hasattr(v, "to") and not isinstance(v, (list, str)) else v for k, v in self.items()})


class ProcessorMixin(ConfigMixin):
    config_name = "preprocessor_config.json"

    @staticmethod
    def _check_return_tensors(return_tensors: Optional[str]) -> None:
        if return_tensors not in (None, "pt"):
            raise ValueError("only return_tensors='pt' is supported")


class AutoProcessor:
    """Load the processor a repo declares: ``AutoProcessor.from_pretrained(repo)``."""

    @staticmethod
    def from_pretrained(repo: str, subfolder: Optional[str] = None, **kwargs):
        import sculptors

        hub_kwargs = {k: kwargs.pop(k) for k in list(kwargs) if k in HUB_KWARGS}
        name = ProcessorMixin.config_name
        root = resolve_repo(repo, allow_patterns=[name, f"*/{name}"], **hub_kwargs)
        candidates = [subfolder] if subfolder is not None else ["", "processor"]
        for sub in candidates:
            path = os.path.join(root, sub, name)
            if os.path.isfile(path):
                with open(path) as f:
                    config = json.load(f)
                cls = getattr(sculptors, config["_class_name"], None)
                if cls is None:
                    raise ValueError(f"unknown processor class {config['_class_name']!r}")
                return cls.from_config(config, **kwargs)
        raise FileNotFoundError(f"no {name} found in {repo!r}")
