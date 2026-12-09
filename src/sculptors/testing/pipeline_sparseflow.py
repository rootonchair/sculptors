"""SparseFlow: dummy pipelines for the test suite. Not a model, and no trained weights exist for it.

A small two-stage sparse flow architecture built from the library's own blocks. It gives the loader, the
schedulers, the server and the contract test (``tests/test_pipeline_contract.py``) pipelines of each task to
run without downloading anything, and is the reference implementation of each task's call contract:

- ``SparseFlowShapePipeline``: image-to-3D with a denoising loop.
- ``SparseFlowTexturePipeline``: mesh texturing.
- ``SparseFlowPipeline``: image-to-3D with a texture stage (the two above, sharing components).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Union

import torch

from ..geom.extract import extract_surface
from ..geom.sdf import _triangle_samples, normalize_to_unit_cube
from ..geom.simplify import decimate
from ..geom.uv import uv_unwrap
from ..pipelines.outputs import ImageTo3DOutput, MeshOutput
from ..pipelines.pipeline_utils import ImageTo3DPipeline, MeshTexturingPipeline, Pipeline, per_stage
from ..raster.bake import bake_texture
from ..schedulers.guidance import classifier_free_guidance
from ..sparse import SparseTensor, sample_sparse_field
from ..utils import logging
from ..utils.mesh import Material, Mesh
from ..utils.sdf import SDFGrid
from ..utils.torch_utils import randn_tensor

logger = logging.get_logger(__name__)

Callback = Callable[["Pipeline", str, int, torch.Tensor, dict], Optional[dict]]


@dataclass
class SparseFlowShapeOutput(ImageTo3DOutput):
    sdfs: Optional[List[SDFGrid]] = None  # with output_type="sdf"


@dataclass
class SparseFlowTextureOutput(MeshOutput):
    latents: Optional[Any] = None  # with output_type="latent"


class _SparseFlowBase(Pipeline):
    _optional_components = ("background_remover",)

    # Copied from sculptors.pipelines.triposg.pipeline_triposg.TripoSGPipeline.remove_background
    def remove_background(self, images: list) -> list:
        """
        Get the foreground mask of every image from the `background_remover` component.

        Args:
            images (`list`):
                The images, as `PIL.Image.Image`, `np.ndarray` or `torch.Tensor`.

        Returns:
            `list`: One mask per image, or `None` for an image that keeps its own alpha channel. Every entry is
            `None` when the pipeline has no `background_remover`. A fully opaque alpha channel says nothing
            about the object, so such an image gets a mask too.
        """
        masks = [None] * len(images)
        if self.background_remover is None or self.image_processor.config.get("background") == "none":
            return masks
        tensors = [self.image_processor.to_tensor(im) for im in images]
        todo = [i for i, (_, alpha) in enumerate(tensors) if alpha is None or bool((alpha > 0.99).all())]
        if todo:
            with self.on_device(self.background_remover) as remover:
                predicted = remover.predict_masks([tensors[i][0] for i in todo])
            for i, mask in zip(todo, predicted):
                masks[i] = mask
        return masks

    # Copied from sculptors.pipelines.triposg.pipeline_triposg.TripoSGPipeline.encode_image
    def encode_image(self, image) -> torch.Tensor:
        """
        Encode one or several images into conditioning tokens: background removal, the processor, then the image
        encoder.

        Args:
            image (`PIL.Image.Image`, `np.ndarray`, `torch.Tensor` or a `list` of them):
                The image or images.

        Returns:
            `torch.Tensor` of shape `(batch_size, sequence_length, hidden_size)`: The tokens of the image encoder
            (its `last_hidden_state` when it is a 🤗 Transformers model).
        """
        images = self.image_processor.as_list(image)
        inputs = self.image_processor(images=images, masks=self.remove_background(images), return_tensors="pt")
        with self.on_device(self.image_encoder) as enc:
            out = enc(inputs.pixel_values.to(self.device, enc.dtype))
        return getattr(out, "last_hidden_state", out)

    def denoise(self, model, latents, cond: torch.Tensor, num_inference_steps: int, guidance_scale: float,
                callback_on_step_end: Optional[Callback], stage: str):
        """The sampling loop, shared by dense and sparse stages. ``latents`` is a Tensor or a SparseTensor."""
        sparse = isinstance(latents, SparseTensor)
        self.scheduler.set_timesteps(num_inference_steps, device=self.device)
        uncond = torch.zeros_like(cond)
        with self.on_device(model):
            for i, t in enumerate(self.progress_bar(self.scheduler.timesteps, desc=stage)):
                if self.interrupt:  # set by a callback: stop sampling
                    break
                v = model(latents, t, cond, return_dict=False)[0]
                if guidance_scale != 1.0:
                    v_uncond = model(latents, t, uncond, return_dict=False)[0]
                    if sparse:
                        v = v.replace(classifier_free_guidance(v.feats, v_uncond.feats, guidance_scale))
                    else:
                        v = classifier_free_guidance(v, v_uncond, guidance_scale)
                if sparse:
                    latents = latents.replace(self.scheduler.step(v.feats, t, latents.feats).prev_sample)
                else:
                    latents = self.scheduler.step(v, t, latents).prev_sample
                if callback_on_step_end is not None:
                    out = callback_on_step_end(self, stage, i, t, {"latents": latents}) or {}
                    latents = out.get("latents", latents)
        return latents


class SparseFlowShapePipeline(_SparseFlowBase, ImageTo3DPipeline):
    """Image -> mesh."""

    output_types = ("mesh", "sdf", "latent")
    stages = ("structure", "shape")

    def __init__(self, image_processor, image_encoder, structure_transformer, latent_transformer, shape_vae, scheduler, background_remover=None):
        super().__init__()
        self.register_modules(image_processor=image_processor, image_encoder=image_encoder, structure_transformer=structure_transformer,
                                 latent_transformer=latent_transformer, shape_vae=shape_vae, scheduler=scheduler,
                                 background_remover=background_remover)

    @torch.no_grad()
    def __call__(
        self,
        image,
        *,
        num_inference_steps=25,
        guidance_scale=3.0,
        generator=None,
        latents=None,
        output_type: str = "mesh",
        face_count: Optional[int] = None,
        return_dict: bool = True,
        callback_on_step_end: Optional[Callback] = None,
    ):
        """
        Args:
            image: PIL image, array, tensor, or a list of them.
            num_inference_steps, guidance_scale: one value for both samplings, or ``{"structure": ..., "shape": ...}``.
            generator: one generator, or one per image.
            latents: starting noise as ``{"structure": (B, C, R, R, R), "shape": (N, C)}``; either may be left out.
            output_type: ``"mesh"``, ``"sdf"`` (sparse ``SDFGrid`` s in ``.sdfs``) or ``"latent"`` (a SparseTensor).
            face_count: simplify each mesh to this many triangles.
            callback_on_step_end: ``fn(pipe, stage, step, timestep, {"latents"})``; may return ``{"latents": ...}``.
        """
        self._interrupt = False
        if output_type not in self.output_types:
            raise ValueError(f"unknown output_type {output_type!r}")
        steps = {"structure": 25, "shape": 25, **per_stage(num_inference_steps, self.stages, "num_inference_steps")}
        guidance = {"structure": 3.0, "shape": 3.0, **per_stage(guidance_scale, self.stages, "guidance_scale")}
        noise = per_stage(latents if isinstance(latents, dict) or latents is None else {"structure": latents}, self.stages, "latents")
        cond = self.encode_image(image)
        batch, dtype, device = cond.shape[0], cond.dtype, self.device

        # Stage 1: occupancy on a dense low-resolution grid.
        r = self.structure_transformer.resolution
        x = noise.get("structure")
        if x is None:
            x = randn_tensor((batch, self.structure_transformer.in_channels, r, r, r), generator, device, dtype)
        x = self.denoise(self.structure_transformer, x.to(device, dtype), cond, steps["structure"], guidance["structure"],
                         callback_on_step_end, "structure")
        occupancy = x[:, 0] > 0
        for b in range(batch):
            if not occupancy[b].any():
                logger.warning("structure stage produced no occupied voxel; keeping the most likely one")
                occupancy[b].view(-1)[x[b, 0].argmax()] = True
        coords = occupancy.nonzero().to(torch.int32)

        # Stage 2: latents on the occupied voxels.
        feats = noise.get("shape")
        if feats is None:
            shared = generator[0] if isinstance(generator, (list, tuple)) else generator  # the voxels are not per image
            feats = randn_tensor((coords.shape[0], self.latent_transformer.in_channels), shared, device, dtype)
        slat = SparseTensor(coords, feats.to(device, dtype), r, batch)
        slat = self.denoise(self.latent_transformer, slat, cond, steps["shape"], guidance["shape"], callback_on_step_end, "shape")
        if output_type == "latent":
            return SparseFlowShapeOutput(latents=slat) if return_dict else (None, slat, None)

        # Decode to a sparse SDF and extract the surface.
        with self.on_device(self.shape_vae) as vae:
            sdf = vae.decode(slat, return_dict=False)[0]
        bounds = torch.tensor([[-1.0] * 3, [1.0] * 3])  # the common frame of finished meshes
        grids = []
        for b in range(batch):
            sel = sdf.coords[:, 0] == b
            grids.append(SDFGrid(sdf.feats[sel, 0].float(), sdf.resolution, bounds, sdf.coords[sel, 1:]))
        if output_type == "sdf":
            return SparseFlowShapeOutput(sdfs=grids) if return_dict else (None, None, grids)
        meshes = [extract_surface(g).to("cpu") for g in grids]
        if face_count is not None:
            meshes = [decimate(m, face_count) for m in meshes]
        for m in meshes:
            m.metadata = self.provenance()
        return SparseFlowShapeOutput(meshes=meshes) if return_dict else (meshes, None, None)


class SparseFlowTexturePipeline(_SparseFlowBase, MeshTexturingPipeline):
    """Mesh + reference image -> the same mesh with a material (new UVs when it has none, baked PBR maps)."""

    output_types = ("mesh", "latent")
    stages = ("texture",)

    def __init__(self, image_processor, image_encoder, texture_transformer, texture_decoder, scheduler, background_remover=None):
        super().__init__()
        self.register_modules(image_processor=image_processor, image_encoder=image_encoder, texture_transformer=texture_transformer,
                                 texture_decoder=texture_decoder, scheduler=scheduler, background_remover=background_remover)

    @staticmethod
    def voxelize_surface(mesh: Mesh, resolution: int) -> torch.Tensor:
        """Voxels (N, 3) of a ``[-0.5, 0.5]^3`` mesh's surface at ``resolution``."""
        tri = (mesh.vertices[mesh.faces] + 0.5) * resolution
        pts, _ = _triangle_samples(tri, spacing=0.5)
        return torch.unique(pts.floor().long().clamp(0, resolution - 1), dim=0)

    @torch.no_grad()
    def __call__(
        self,
        mesh: Union[Mesh, List[Mesh]],
        image,
        *,
        num_inference_steps=25,
        guidance_scale=3.0,
        generator=None,
        latents=None,
        resolution: int = 64,
        texture_size: int = 1024,
        output_type: str = "mesh",
        return_dict: bool = True,
        callback_on_step_end: Optional[Callback] = None,
    ):
        """
        Args:
            mesh: one mesh or a list; ``image`` must then be one image per mesh.
            latents: starting noise (N, C) on the surface voxels.
            resolution: voxel resolution of the PBR field generated on the surface.
            texture_size: side of the baked maps in pixels.
            output_type: ``"mesh"`` or ``"latent"`` (per-voxel PBR latents as a SparseTensor).
        """
        self._interrupt = False
        if output_type not in self.output_types:
            raise ValueError(f"unknown output_type {output_type!r}")
        steps = {"texture": 25, **per_stage(num_inference_steps, self.stages, "num_inference_steps")}["texture"]
        guidance = {"texture": 3.0, **per_stage(guidance_scale, self.stages, "guidance_scale")}["texture"]
        meshes = [mesh] if isinstance(mesh, Mesh) else list(mesh)
        cond = self.encode_image(image)
        if cond.shape[0] != len(meshes):
            raise ValueError(f"got {len(meshes)} mesh(es) and {cond.shape[0]} image(s)")
        device, dtype = self.device, cond.dtype

        normalized, coords = [], []
        for b, m in enumerate(meshes):
            if m.num_faces == 0:
                raise ValueError("cannot texture an empty mesh")
            n, _ = normalize_to_unit_cube(m.to("cpu"), 0.5, padding=1.0 / resolution)
            xyz = self.voxelize_surface(n, resolution)
            normalized.append(n)
            coords.append(torch.cat([torch.full_like(xyz[:, :1], b), xyz], 1))
        coords = torch.cat(coords).to(device)
        if isinstance(latents, dict):
            latents = per_stage(latents, self.stages, "latents").get("texture")
        if latents is None:
            shared = generator[0] if isinstance(generator, (list, tuple)) else generator
            latents = randn_tensor((coords.shape[0], self.texture_transformer.in_channels), shared, device, dtype)
        slat = SparseTensor(coords, latents.to(device, dtype), resolution, len(meshes))
        slat = self.denoise(self.texture_transformer, slat, cond, steps, guidance, callback_on_step_end, "texture")
        if output_type == "latent":
            return SparseFlowTextureOutput(latents=slat) if return_dict else (None, None, slat)

        with self.on_device(self.texture_decoder) as dec:
            pbr = dec(slat, return_dict=False)[0]
        pbr = pbr.replace(pbr.feats.float()).to("cpu")
        results = []
        for b, m in enumerate(meshes):
            out = m.to("cpu") if m.uvs is not None else uv_unwrap(m.to("cpu"))
            n_uv = normalize_to_unit_cube(out, 0.5, padding=1.0 / resolution)[0]

            def field(points: torch.Tensor, b=b) -> torch.Tensor:
                values, hit = sample_sparse_field(pbr, (points + 0.5) * resolution, batch_index=b)
                values[~hit] = 0.5
                return values

            tex, _ = bake_texture(n_uv, field, texture_size)
            out.material = Material(base_color=tex[..., :3], metallic=tex[..., 3:4], roughness=tex[..., 4:5])
            out.metadata = {**m.metadata, **self.provenance(texture_size=texture_size, voxel_resolution=resolution)}
            results.append(out)
        return SparseFlowTextureOutput(meshes=results) if return_dict else (results, None, None)


class SparseFlowPipeline(_SparseFlowBase, ImageTo3DPipeline):
    """Image -> textured mesh in one call: the shape pipeline followed by the texture pipeline."""

    output_types = ("mesh", "latent")
    stages = ("structure", "shape", "texture")

    def __init__(self, image_processor, image_encoder, structure_transformer, latent_transformer, shape_vae, texture_transformer, texture_decoder, scheduler,
                 background_remover=None):
        super().__init__()
        self.register_modules(image_processor=image_processor, image_encoder=image_encoder, structure_transformer=structure_transformer,
                                 latent_transformer=latent_transformer, shape_vae=shape_vae, texture_transformer=texture_transformer,
                                 texture_decoder=texture_decoder, scheduler=scheduler, background_remover=background_remover)

    # The two stages as stand-alone pipelines sharing this pipeline's components.
    @property
    def shape_pipeline(self) -> SparseFlowShapePipeline:
        pipe = SparseFlowShapePipeline(**{k: getattr(self, k) for k in SparseFlowShapePipeline._get_signature_keys()[0]})
        pipe._offload_device, pipe._provenance = self._offload_device, self._provenance
        return pipe

    @property
    def texture_pipeline(self) -> SparseFlowTexturePipeline:
        pipe = SparseFlowTexturePipeline(**{k: getattr(self, k) for k in SparseFlowTexturePipeline._get_signature_keys()[0]})
        pipe._offload_device, pipe._provenance = self._offload_device, self._provenance
        return pipe

    @torch.no_grad()
    def __call__(
        self,
        image,
        *,
        num_inference_steps=25,
        guidance_scale=3.0,
        generator=None,
        latents=None,
        resolution: int = 64,
        texture: bool = True,
        texture_size: int = 1024,
        output_type: str = "mesh",
        face_count: Optional[int] = None,
        return_dict: bool = True,
        callback_on_step_end: Optional[Callback] = None,
    ):
        """``output_type="latent"`` gives the shape latents. The other arguments are those of the two pipelines;
        a dict for ``num_inference_steps``, ``guidance_scale`` or ``latents`` names ``structure``, ``shape``, ``texture``."""
        if output_type not in self.output_types:
            raise ValueError(f"unknown output_type {output_type!r}")
        steps = per_stage(num_inference_steps, self.stages, "num_inference_steps")
        guidance = per_stage(guidance_scale, self.stages, "guidance_scale")
        noise = per_stage(latents if isinstance(latents, dict) or latents is None else {"structure": latents}, self.stages, "latents")

        def only(values: dict, names) -> dict:
            return {k: v for k, v in values.items() if k in names}

        shape = self.shape_pipeline(
            image=image, num_inference_steps={"structure": 25, "shape": 25, **only(steps, ("structure", "shape"))},
            guidance_scale={"structure": 3.0, "shape": 3.0, **only(guidance, ("structure", "shape"))}, generator=generator,
            latents=only(noise, ("structure", "shape")) or None, output_type=output_type, face_count=face_count,
            callback_on_step_end=callback_on_step_end)
        if output_type == "latent":
            return ImageTo3DOutput(latents=shape.latents) if return_dict else (None, shape.latents)
        meshes = shape.meshes
        if texture:
            images = image if isinstance(image, (list, tuple)) else [image] * len(meshes)
            meshes = self.texture_pipeline(
                mesh=meshes, image=list(images), num_inference_steps=steps.get("texture", 25),
                guidance_scale=guidance.get("texture", 3.0), generator=generator, latents=noise.get("texture"),
                resolution=resolution, texture_size=texture_size, callback_on_step_end=callback_on_step_end).meshes
        return ImageTo3DOutput(meshes=meshes) if return_dict else (meshes, None)
