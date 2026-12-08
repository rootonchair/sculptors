"""Helpers shared by the conversion scripts in this folder.

A conversion script turns a model's original repository into a sculptors pipeline folder: one subfolder per
component and a ``sculptors_index.json`` that names them. The sculptors models keep the original parameter names,
so weight files are reused as they are; a script writes configs and the index, and a parity test against the
original repository comes with it.

The scripts are not part of the installed package, as in diffusers: run them from a clone of the repository.
"""

from __future__ import annotations

import json
import os
import shutil
from typing import Optional

from sculptors.utils.hub_utils import INDEX_NAME, library_version

# The layout the scripts write, recorded in the index of a converted folder.
# 2: the scheduler lives in ``scheduler/scheduler_config.json``, and model configs name their class.
# 3: Pixal3D has an image processor class of its own.
# 4: TripoSG records the precision its authors run it in, for ``dtype="auto"``.
# 5: components have common names: ``image_processor``, and ``<stage>_transformer`` for the flow models.
LAYOUT_VERSION = 5


def place(src: str, dst: str) -> None:
    """Put the file ``src`` at ``dst`` without duplicating it on disk when the filesystem allows."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.lexists(dst):
        os.remove(dst)
    try:
        os.link(os.path.realpath(src), dst)
    except OSError:
        shutil.copyfile(src, dst)


def read_json(path: str) -> dict:
    """A JSON config without its private keys."""
    with open(path) as f:
        return {k: v for k, v in json.load(f).items() if not k.startswith("_")}


def start_conversion(output_dir: str) -> None:
    """Create ``output_dir`` and remove the index of an earlier conversion: a folder without an index is unfinished."""
    os.makedirs(output_dir, exist_ok=True)
    if os.path.isfile(os.path.join(output_dir, INDEX_NAME)):
        os.remove(os.path.join(output_dir, INDEX_NAME))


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
