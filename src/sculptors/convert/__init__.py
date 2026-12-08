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

import json
import os
import shutil
from typing import Callable, Dict, Optional

from ..utils.hub_utils import INDEX_NAME, library_version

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


# The layout the converters write. A folder converted with another one is written again on the next load.
# 2: the scheduler lives in ``scheduler/scheduler_config.json``, and model configs name their class.
# 3: Pixal3D has an image processor class of its own.
# 4: TripoSG records the precision its authors run it in, for ``dtype="auto"``.
LAYOUT_VERSION = 4


def is_converted(output_dir: str) -> bool:
    """Whether ``output_dir`` holds a finished conversion in the current layout."""
    path = os.path.join(output_dir, INDEX_NAME)
    if not os.path.isfile(path):
        return False
    with open(path) as f:
        return json.load(f).get("_layout_version") == LAYOUT_VERSION


def start_conversion(output_dir: str) -> None:
    """Clear what an earlier layout left in ``output_dir``: its index, and the folder of the scheduler's old name."""
    if os.path.isfile(os.path.join(output_dir, INDEX_NAME)):
        os.remove(os.path.join(output_dir, INDEX_NAME))
    shutil.rmtree(os.path.join(output_dir, "sampler"), ignore_errors=True)


def write_model_config(folder: str, class_name: str, config: dict) -> None:
    """Write a model's ``config.json`` the way ``ModelMixin.save_pretrained`` does."""
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "config.json"), "w") as f:
        json.dump({"_class_name": class_name, "_sculptors_version": library_version(), **config}, f, indent=2)


def write_index(output_dir: str, class_name: str, repo_id: str, components: dict, dtype: Optional[str] = None) -> None:
    """Write the pipeline index. Written last: its presence marks a finished conversion.

    ``dtype``: the precision the authors run the whole pipeline in, when it is not float32. ``dtype="auto"`` casts
    the components that have no config of ours, such as a transformers image encoder, to it."""
    index = {"_class_name": class_name, "_sculptors_version": library_version(), "_converted_from": repo_id,
             "_layout_version": LAYOUT_VERSION, **({"_dtype": dtype} if dtype else {}), "components": components}
    with open(os.path.join(output_dir, INDEX_NAME), "w") as f:
        json.dump(index, f, indent=2)


from . import pixal3d, trellis, trellis2, triposg  # noqa: E402,F401  (register the converters)
