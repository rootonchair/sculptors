"""``sculptors.pipeline(task)``: the one-liner, as in ``transformers.pipeline``."""

from __future__ import annotations

from typing import Any, Optional, Union

import torch

import PIL.Image
import PIL.ImageOps

from ..utils.loading import _read_bytes, load_mesh
from .pipeline_utils import Pipeline

# task -> (default model repo or None, input kind). "image-to-3d" is a Hub task tag; the mesh tasks are
# sculptors' own names.
TASKS = {
    "image-to-3d": {"default": None, "input": "image"},
    "mesh-to-mesh": {"default": "classical", "input": "mesh"},
    "mesh-texturing": {"default": None, "input": "mesh"},
}
ALIASES = {"mesh-retopology": "mesh-to-mesh"}


def _open_image(source: str) -> PIL.Image.Image:
    """A path or URL as a PIL image, alpha kept: for these pipelines it is the object mask."""
    import io

    image = PIL.ImageOps.exif_transpose(PIL.Image.open(io.BytesIO(_read_bytes(source))))
    return image if image.mode in ("RGB", "RGBA") else image.convert("RGBA" if "A" in image.getbands() else "RGB")


class TaskPipeline:
    """Callable wrapper: accepts a path, URL or loaded object and returns the first result."""

    def __init__(self, task: str, pipe: Pipeline):
        self.task, self.pipe = task, pipe

    def __call__(self, inputs: Any, **kwargs):
        many = isinstance(inputs, (list, tuple))
        items = list(inputs) if many else [inputs]
        if TASKS[self.task]["input"] == "image":
            out = self.pipe(image=[_open_image(x) if isinstance(x, str) else x for x in items], **kwargs)
        else:
            if "image" in kwargs and isinstance(kwargs["image"], str):
                kwargs["image"] = _open_image(kwargs["image"])
            out = self.pipe(mesh=[load_mesh(x) for x in items], **kwargs)
        return out.meshes if many else out.meshes[0]


def pipeline(task: str, model: Optional[Union[str, Pipeline]] = None, *, device: Optional[str] = None,
             dtype: Optional[torch.dtype] = None, **kwargs) -> TaskPipeline:
    """Build a ready-to-call pipeline for ``task``.

    ``model``: a repo id, a local path or a loaded pipeline. Without it the
    task's default is used, when the task has one.
    """
    task = ALIASES.get(task, task)
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}; available: {sorted(TASKS)}")
    if model is None:
        model = TASKS[task]["default"]
        if model is None:
            raise ValueError(
                f"task {task!r} has no default checkpoint yet (no ported model has been published); "
                "pass model=<repo id or local pipeline folder>")
    if isinstance(model, Pipeline):
        pipe = model
    elif model == "classical":
        from .classical import ClassicalRetopologyPipeline

        pipe = ClassicalRetopologyPipeline()
    else:
        pipe = Pipeline.from_pretrained(model, dtype=dtype, **kwargs)
    if pipe.task != task:
        raise ValueError(f"{type(pipe).__name__} is a {pipe.task} pipeline, not a {task} one")
    if device is not None:
        pipe.to(device)
    return TaskPipeline(task, pipe)
