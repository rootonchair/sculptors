"""ImageToCleanAssetPipeline: shape -> retopology -> texture as one ready-made pipeline."""

from __future__ import annotations

from typing import Optional

import torch

from ..hub.pipeline_utils import Pipeline
from .classical import ClassicalRetopologyPipeline
from .outputs import AssetOutput


class ImageToCleanAssetPipeline(Pipeline):
    """Wraps a family's image-to-asset pipeline and inserts a retopology pipeline between its two stages.

    ``base`` is any pipeline exposing ``shape_pipeline`` and ``texture_pipeline``
    (e.g. ``SparseFlowPipeline``). ``retopology`` is any pipeline called as
    ``retopology(mesh=..., face_count=...)`` and returning ``.meshes``; it is
    passed as a loaded object, the way diffusers takes ``controlnet=``.
    """

    component_names = ("base", "retopology")
    optional_components = ("retopology",)

    def __init__(self, base: Pipeline, retopology: Optional[Pipeline] = None):
        if not (hasattr(base, "shape_pipeline") and hasattr(base, "texture_pipeline")):
            raise TypeError(f"{type(base).__name__} does not expose shape_pipeline and texture_pipeline")
        self.register_components(base=base, retopology=retopology or ClassicalRetopologyPipeline())

    @classmethod
    def from_pretrained(cls, repo: str, *, retopology: Optional[Pipeline] = None, **kwargs):
        return cls(Pipeline.from_pretrained(repo, **kwargs), retopology)

    def save_pretrained(self, save_directory: str, **kwargs) -> None:
        """Saves the base pipeline; the retopology component is passed again at load time."""
        self.base.save_pretrained(save_directory, **kwargs)

    @torch.no_grad()
    def __call__(
        self,
        image,
        face_count: Optional[int] = None,
        num_inference_steps: int = 25,
        guidance_scale: float = 3.0,
        generator: Optional[torch.Generator] = None,
        texture_size: int = 1024,
        return_dict: bool = True,
        callback_on_step_end=None,
        retopology_kwargs: Optional[dict] = None,
    ):
        """
        Args:
            face_count: target triangle count handed to the retopology pipeline.
            retopology_kwargs: extra arguments for the retopology call (e.g. ``{"hard_budget": True}``).
        """
        common = dict(num_inference_steps=num_inference_steps, guidance_scale=guidance_scale, generator=generator,
                      callback_on_step_end=callback_on_step_end)
        meshes = self.base.shape_pipeline(image=image, **common).meshes
        clean = self.retopology(mesh=meshes, face_count=face_count, **(retopology_kwargs or {})).meshes
        images = image if isinstance(image, (list, tuple)) else [image] * len(clean)
        assets = self.base.texture_pipeline(mesh=clean, image=list(images), texture_size=texture_size, **common).assets
        for a in assets:
            a.provenance.update(retopology=type(self.retopology).__name__, target_face_count=face_count)
        return AssetOutput(assets) if return_dict else (assets,)
