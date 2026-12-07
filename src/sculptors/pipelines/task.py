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
    "text-to-3d": {"default": None, "input": "text"},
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
    """
    What [`pipeline`] returns: a pipeline wrapped so that it takes its task's input by position and accepts file
    paths and URLs.

    Args:
        task (`str`):
            The task of the wrapped pipeline.
        pipe ([`Pipeline`]):
            The wrapped pipeline, also available as the `pipe` attribute.
    """

    def __init__(self, task: str, pipe: Pipeline):
        self.task, self.pipe = task, pipe

    def __call__(self, inputs: Any, **kwargs):
        """
        Run the pipeline on one input or a list of inputs.

        Args:
            inputs (`str`, `PIL.Image.Image`, [`Mesh`] or a `list` of them):
                The input of the task. For the image and mesh tasks a string is a path or a URL: images are
                opened keeping their alpha channel, which is the object mask, and meshes are read with
                [`load_mesh`]. For `"text-to-3d"` a string is the prompt.
            kwargs (keyword arguments, *optional*):
                Passed to the pipeline's `__call__`.

        Returns:
            [`Mesh`] or `List[Mesh]`: The finished mesh, or a list of them when `inputs` is a list.
        """
        many = isinstance(inputs, (list, tuple))
        items = list(inputs) if many else [inputs]
        if TASKS[self.task]["input"] == "image":
            out = self.pipe(image=[_open_image(x) if isinstance(x, str) else x for x in items], **kwargs)
        elif TASKS[self.task]["input"] == "text":
            out = self.pipe(prompt=items, **kwargs)
        else:
            if "image" in kwargs and isinstance(kwargs["image"], str):
                kwargs["image"] = _open_image(kwargs["image"])
            out = self.pipe(mesh=[load_mesh(x) for x in items], **kwargs)
        return out.meshes if many else out.meshes[0]


def pipeline(task: str, model: Optional[Union[str, Pipeline]] = None, *, device: Optional[str] = None,
             dtype: Optional[torch.dtype] = None, **kwargs) -> TaskPipeline:
    """
    Build a ready-to-call pipeline for a task, as `transformers.pipeline` does.

    Args:
        task (`str`):
            `"image-to-3d"`, `"text-to-3d"`, `"mesh-to-mesh"` or `"mesh-texturing"`. `"mesh-retopology"` is accepted as an
            earlier name of `"mesh-to-mesh"`.
        model (`str` or [`Pipeline`], *optional*):
            A repository id, a local folder, or a loaded pipeline. Without it the task's default is used:
            [`ClassicalRetopologyPipeline`] for `"mesh-to-mesh"`. The other tasks have no default yet.
        device (`str`, *optional*):
            The device to move the pipeline to.
        dtype (`torch.dtype` or `str`, *optional*):
            Passed to [`Pipeline.from_pretrained`].
        kwargs (keyword arguments, *optional*):
            Passed to [`Pipeline.from_pretrained`].

    Returns:
        [`~pipelines.task.TaskPipeline`]: The pipeline, wrapped to take paths and return meshes directly.

    Raises:
        `ValueError`: If the task is unknown, has no default model and none was given, or `model` is a pipeline
        of another task.

    Examples:

    ```py
    >>> import sculptors as sc

    >>> to_3d = sc.pipeline("image-to-3d", "VAST-AI/TripoSG", device="cuda")
    >>> mesh = to_3d("cutout.png")  # an alpha channel in the file is kept as the object mask

    >>> retopo = sc.pipeline("mesh-to-mesh")
    >>> low = retopo("scan.obj", face_count=6000)
    ```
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
