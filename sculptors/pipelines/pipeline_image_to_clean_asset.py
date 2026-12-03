"""ImageToCleanAssetPipeline: generation -> retopology -> texturing as one image-to-3D pipeline."""

from __future__ import annotations

from typing import Optional

import torch

from .classical import ClassicalRetopologyPipeline
from .outputs import ImageTo3DOutput
from .pipeline_utils import ImageTo3DPipeline, Pipeline


class ImageToCleanAssetPipeline(ImageTo3DPipeline):
    """A composite: an image-to-3D pipeline, a mesh-to-mesh pipeline on its result, and optionally a
    mesh-texturing pipeline on that.

    ``base`` is any image-to-3D pipeline. ``retopology`` is any mesh-to-mesh pipeline (the classical one by
    default). ``texture`` is any mesh-texturing pipeline, or None for an untextured result: retopology changes
    the faces, so a material made by ``base`` does not survive it. The components are passed as loaded
    pipelines, the way diffusers takes ``controlnet=``.
    """

    component_names = ("base", "retopology", "texture")
    optional_components = ("retopology", "texture")

    def __init__(self, base: Pipeline, retopology: Optional[Pipeline] = None, texture: Optional[Pipeline] = None):
        for pipe, task in ((base, "image-to-3d"), (retopology, "mesh-to-mesh"), (texture, "mesh-texturing")):
            if pipe is not None and getattr(pipe, "task", None) != task:
                raise TypeError(f"{type(pipe).__name__} is not a {task} pipeline")
        self.register_components(base=base, retopology=retopology or ClassicalRetopologyPipeline(), texture=texture)

    @classmethod
    def from_pretrained(cls, repo: str, *, retopology: Optional[Pipeline] = None, texture: Optional[Pipeline] = None, **kwargs):
        return cls(Pipeline.from_pretrained(repo, **kwargs), retopology, texture)

    def save_pretrained(self, save_directory: str, **kwargs) -> None:
        """Saves the base pipeline; the other components are passed again at load time."""
        self.base.save_pretrained(save_directory, **kwargs)

    @torch.no_grad()
    def __call__(
        self,
        image,
        *,
        output_type: str = "mesh",
        face_count: Optional[int] = None,
        return_dict: bool = True,
        base_kwargs: Optional[dict] = None,
        retopology_kwargs: Optional[dict] = None,
        texture_kwargs: Optional[dict] = None,
    ):
        """
        Args:
            image: one image or a list, as the base pipeline takes it.
            face_count: target triangle count handed to the retopology pipeline.
            base_kwargs, retopology_kwargs, texture_kwargs: extra arguments for each component's call, e.g.
                ``base_kwargs={"num_inference_steps": 30, "generator": g}``.
        """
        if output_type != "mesh":
            raise ValueError(f"unknown output_type {output_type!r}")
        meshes = self.base(image=image, **(base_kwargs or {})).meshes
        meshes = self.retopology(mesh=[m.to("cpu") for m in meshes], face_count=face_count, **(retopology_kwargs or {})).meshes
        if self.texture is not None:
            images = image if isinstance(image, (list, tuple)) else [image] * len(meshes)
            meshes = self.texture(mesh=meshes, image=list(images), **(texture_kwargs or {})).meshes
        return ImageTo3DOutput(meshes=meshes) if return_dict else (meshes, None)
