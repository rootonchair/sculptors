"""ImageToCleanAssetPipeline: generation -> retopology -> texturing as one image-to-3D pipeline."""

from __future__ import annotations

from typing import Optional

import torch

from .classical import ClassicalRetopologyPipeline
from .outputs import ImageTo3DOutput
from .pipeline_utils import ImageTo3DPipeline, Pipeline


class ImageToCleanAssetPipeline(ImageTo3DPipeline):
    """
    Composite pipeline for image-to-3D generation followed by retopology and, optionally, texturing.

    It runs an image-to-3D pipeline, a mesh-to-mesh pipeline on its result, and a mesh-texturing pipeline on
    that when one is given. Its components are loaded pipelines, passed in the way 🤗 Diffusers takes
    `controlnet=`.

    This pipeline inherits from [`ImageTo3DPipeline`].

    Args:
        base ([`ImageTo3DPipeline`]):
            The pipeline that generates the mesh.
        retopology ([`MeshToMeshPipeline`], *optional*):
            The pipeline that reduces the mesh. Defaults to [`ClassicalRetopologyPipeline`].
        texture ([`MeshTexturingPipeline`], *optional*):
            The pipeline that textures the reduced mesh. Without it the result is untextured: retopology
            changes the faces, so a material made by `base` does not survive it.
    """

    component_names = ("base", "retopology", "texture")
    optional_components = ("retopology", "texture")

    def __init__(self, base: Pipeline, retopology: Optional[Pipeline] = None, texture: Optional[Pipeline] = None):
        for pipe, task in ((base, "image-to-3d"), (retopology, "mesh-to-mesh"), (texture, "mesh-texturing")):
            if pipe is not None and getattr(pipe, "task", None) != task:
                raise TypeError(f"{type(pipe).__name__} is not a {task} pipeline")
        self.register_components(base=base, retopology=retopology or ClassicalRetopologyPipeline(), texture=texture)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str, *, retopology: Optional[Pipeline] = None, texture: Optional[Pipeline] = None, **kwargs):
        """
        Load the base pipeline from a repository and wrap it.

        Args:
            pretrained_model_name_or_path (`str` or `os.PathLike`):
                The repository or folder of the image-to-3D pipeline.
            retopology ([`MeshToMeshPipeline`], *optional*):
                The retopology pipeline. Defaults to [`ClassicalRetopologyPipeline`].
            texture ([`MeshTexturingPipeline`], *optional*):
                The texturing pipeline.
            kwargs (keyword arguments, *optional*):
                Passed to [`Pipeline.from_pretrained`] for the base pipeline.

        Returns:
            [`ImageToCleanAssetPipeline`]
        """
        return cls(Pipeline.from_pretrained(pretrained_model_name_or_path, **kwargs), retopology, texture)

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
        Generate a mesh from an image and reduce it to a face budget.

        Args:
            image (`PIL.Image.Image`, `np.ndarray`, `torch.Tensor` or a `list` of them):
                The image or images, as the base pipeline takes them.
            output_type (`str`, *optional*, defaults to `"mesh"`):
                Only `"mesh"` is supported.
            face_count (`int`, *optional*):
                The target number of triangles, passed to the retopology pipeline.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return an [`ImageTo3DOutput`] or a tuple.
            base_kwargs (`dict`, *optional*):
                Arguments for the call of the base pipeline, for example
                `{"num_inference_steps": 30, "generator": generator}`.
            retopology_kwargs (`dict`, *optional*):
                Arguments for the call of the retopology pipeline, for example `{"hard_budget": True}`.
            texture_kwargs (`dict`, *optional*):
                Arguments for the call of the texturing pipeline.

        Returns:
            [`ImageTo3DOutput`] or `tuple`:
            With `return_dict=True`, an output with `meshes`. Otherwise the tuple `(meshes, None)`.

        Examples:

        ```py
        >>> import torch
        >>> import sculptors as sc

        >>> base = sc.Pipeline.from_pretrained("VAST-AI/TripoSG", dtype=torch.float16).to("cuda")
        >>> pipe = sc.ImageToCleanAssetPipeline(base)
        >>> generator = torch.Generator("cpu").manual_seed(0)
        >>> mesh = pipe(image=image, face_count=5000, base_kwargs={"generator": generator}).meshes[0]
        ```
        """
        if output_type != "mesh":
            raise ValueError(f"unknown output_type {output_type!r}")
        meshes = self.base(image=image, **(base_kwargs or {})).meshes
        meshes = self.retopology(mesh=[m.to("cpu") for m in meshes], face_count=face_count, **(retopology_kwargs or {})).meshes
        if self.texture is not None:
            images = image if isinstance(image, (list, tuple)) else [image] * len(meshes)
            meshes = self.texture(mesh=meshes, image=list(images), **(texture_kwargs or {})).meshes
        return ImageTo3DOutput(meshes=meshes) if return_dict else (meshes, None)
