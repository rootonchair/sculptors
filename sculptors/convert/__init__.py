"""Checkpoint converters: original-repo weights -> a sculptors pipeline folder.

A converter is a function ``convert(repo_id, **hub_kwargs) -> local_dir`` that
downloads the original checkpoint, maps it to sculptors configs and weights,
saves a pipeline repo under the cache and returns its path. It must be
deterministic. Register it for the original repo id::

    @register_converter("org/original-model")
    def convert(repo_id, **hub_kwargs): ...

``Pipeline.from_pretrained("org/original-model")`` then converts on first load.
A model's converter lands together with its parity test against the reference repo.
"""

from __future__ import annotations

import os
from typing import Callable, Dict, Optional

_CONVERTERS: Dict[str, Callable[..., str]] = {}


def register_converter(repo_id: str):
    def deco(fn: Callable[..., str]) -> Callable[..., str]:
        _CONVERTERS[repo_id.lower()] = fn
        return fn

    return deco


def find_converter(repo_id: str) -> Optional[Callable[..., str]]:
    return _CONVERTERS.get(str(repo_id).lower())


def converted_cache_dir(repo_id: str) -> str:
    """Where a converter should write: ``~/.cache/sculptors/<org>--<name>`` (override with SCULPTORS_CACHE)."""
    base = os.environ.get("SCULPTORS_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "sculptors"))
    return os.path.join(base, repo_id.replace("/", "--"))


from . import pixal3d, trellis2, triposg  # noqa: E402,F401  (register the converters)
