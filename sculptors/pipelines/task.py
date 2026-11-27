"""``sculptors.pipeline(task)``: the one-liner, as in ``transformers.pipeline``."""

from __future__ import annotations

from typing import Any, Optional, Union

import torch

from ..hub.pipeline_utils import Pipeline
from ..utils.loading import load_image, load_mesh

# task -> (default model repo or None, input kind). "image-to-3d" is a Hub task tag;
# "mesh-retopology" is sculptors' own name.
TASKS = {
    "image-to-3d": {"default": None, "input": "image"},
    "mesh-retopology": {"default": "classical", "input": "mesh"},
}


class TaskPipeline:
    """Callable wrapper: accepts a path, URL or loaded object and returns the first result."""

    def __init__(self, task: str, pipe: Pipeline):
        self.task, self.pipe = task, pipe

    def __call__(self, inputs: Any, **kwargs):
        if TASKS[self.task]["input"] == "image":
            image = load_image(inputs) if isinstance(inputs, str) else inputs
            out = self.pipe(image=image, **kwargs)
        else:
            out = self.pipe(mesh=load_mesh(inputs) if isinstance(inputs, str) else inputs, **kwargs)
        results = out.to_tuple()[0]
        return results if isinstance(inputs, (list, tuple)) else results[0]


def pipeline(task: str, model: Optional[Union[str, Pipeline]] = None, *, device: Optional[str] = None,
             dtype: Optional[torch.dtype] = None, **kwargs) -> TaskPipeline:
    """Build a ready-to-call pipeline for ``task``.

    ``model``: a repo id, a local path or a loaded pipeline. Without it the
    task's default is used, when the task has one.
    """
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
    if device is not None:
        pipe.to(device)
    return TaskPipeline(task, pipe)
