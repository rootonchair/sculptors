"""SparseFlow pipelines: the library's reference two-stage image-to-3D family.

Shape: image tokens -> dense occupancy flow (where the voxels are) -> sparse
latent flow (what they hold) -> sparse SDF decoder -> surface extraction.
Texture: mesh surface voxels -> sparse latent flow -> per-voxel PBR decoder ->
UV unwrap and bake.

This family exists to exercise and document the pipeline contract end to end
(loading, shared components, samplers, callbacks, offload) and as the template
for ports. It ships no trained weights.
"""

from __future__ import annotations

import warnings
from typing import Callable, List, Optional, Union

import torch

from ...core.mesh import Asset, Material, Mesh
from ...core.sdf import SDFGrid
from ...geom.extract import extract_surface
from ...geom.sdf import _triangle_samples, normalize_to_unit_cube
from ...geom.uv import uv_unwrap
from ...hub.pipeline_utils import Pipeline
from ...raster.bake import bake_texture
from ...samplers.guidance import classifier_free_guidance
from ...sparse import SparseTensor, sample_sparse_field
from ...utils.torch_utils import randn_tensor
from ..outputs import AssetOutput, LatentOutput, MeshOutput, SDFOutput

Callback = Callable[["Pipeline", int, torch.Tensor, dict], Optional[dict]]


class _SparseFlowBase(Pipeline):
    optional_components = ("background_remover",)

    def remove_background(self, images: list) -> list:
        """Foreground masks from the ``background_remover`` component, one per image.

        Images that carry their own alpha channel keep it (their entry is None),
        as does everything when the component is absent.
        """
        masks = [None] * len(images)
        if self.background_remover is None or self.processor.config.get("background") == "none":
            return masks
        tensors = [self.processor.to_tensor(im) for im in images]
        todo = [i for i, (_, alpha) in enumerate(tensors) if alpha is None]
        if todo:
            with self.on_device(self.background_remover) as remover:
                predicted = remover.predict_masks([tensors[i][0] for i in todo])
            for i, mask in zip(todo, predicted):
                masks[i] = mask
        return masks

    def encode_image(self, image) -> torch.Tensor:
        """Raw image(s) -> conditioning tokens (B, L, D): background remover, processor, image encoder.

        The image encoder may be a sculptors model returning tokens or a
        transformers vision model (its ``last_hidden_state`` is used).
        """
        images = self.processor.as_list(image)
        inputs = self.processor(images=images, masks=self.remove_background(images), return_tensors="pt")
        with self.on_device(self.image_encoder) as enc:
            out = enc(inputs.pixel_values.to(self.device, enc.dtype))
        return getattr(out, "last_hidden_state", out)

    def denoise(self, model, latents, cond: torch.Tensor, num_inference_steps: int, guidance_scale: float,
                callback_on_step_end: Optional[Callback], stage: str):
        """The sampling loop, shared by dense and sparse stages. ``latents`` is a Tensor or a SparseTensor."""
        sparse = isinstance(latents, SparseTensor)
        self.sampler.set_timesteps(num_inference_steps, device=self.device)
        uncond = torch.zeros_like(cond)
        with self.on_device(model):
            for i, t in enumerate(self.sampler.timesteps):
                v = model(latents, t, cond)
                if guidance_scale != 1.0:
                    v_uncond = model(latents, t, uncond)
                    if sparse:
                        v = v.replace(classifier_free_guidance(v.feats, v_uncond.feats, guidance_scale))
                    else:
                        v = classifier_free_guidance(v, v_uncond, guidance_scale)
                if sparse:
                    latents = latents.replace(self.sampler.step(v.feats, t, latents.feats).prev_sample)
                else:
                    latents = self.sampler.step(v, t, latents).prev_sample
                if callback_on_step_end is not None:
                    out = callback_on_step_end(self, i, t, {"latents": latents, "stage": stage}) or {}
                    latents = out.get("latents", latents)
        return latents


class SparseFlowShapePipeline(_SparseFlowBase):
    """Image -> mesh."""

    component_names = ("processor", "image_encoder", "structure_flow", "latent_flow", "shape_vae", "sampler",
                       "background_remover")

    def __init__(self, processor, image_encoder, structure_flow, latent_flow, shape_vae, sampler, background_remover=None):
        self.register_components(processor=processor, image_encoder=image_encoder, structure_flow=structure_flow,
                                 latent_flow=latent_flow, shape_vae=shape_vae, sampler=sampler,
                                 background_remover=background_remover)

    @torch.no_grad()
    def __call__(
        self,
        image,
        num_inference_steps: int = 25,
        guidance_scale: float = 3.0,
        generator: Optional[torch.Generator] = None,
        output_type: str = "mesh",
        return_dict: bool = True,
        callback_on_step_end: Optional[Callback] = None,
    ):
        """
        Args:
            image: PIL image, array, tensor, or a list of them.
            output_type: ``"mesh"``, ``"sdf"`` (list of sparse ``SDFGrid``) or ``"latent"`` (SparseTensor).
            callback_on_step_end: ``fn(pipe, step, timestep, {"latents", "stage"})``; may return ``{"latents": ...}``.
        """
        if output_type not in ("mesh", "sdf", "latent"):
            raise ValueError(f"unknown output_type {output_type!r}")
        cond = self.encode_image(image)
        batch, dtype, device = cond.shape[0], cond.dtype, self.device

        # Stage 1: occupancy on a dense low-resolution grid.
        r = self.structure_flow.resolution
        x = randn_tensor((batch, self.structure_flow.in_channels, r, r, r), generator, device, dtype)
        x = self.denoise(self.structure_flow, x, cond, num_inference_steps, guidance_scale, callback_on_step_end, "structure")
        occupancy = x[:, 0] > 0
        for b in range(batch):
            if not occupancy[b].any():
                warnings.warn("structure stage produced no occupied voxel; keeping the most likely one", stacklevel=2)
                occupancy[b].view(-1)[x[b, 0].argmax()] = True
        coords = occupancy.nonzero().to(torch.int32)

        # Stage 2: latents on the occupied voxels.
        noise = randn_tensor((coords.shape[0], self.latent_flow.in_channels), generator, device, dtype)
        latents = SparseTensor(coords, noise, r, batch)
        latents = self.denoise(self.latent_flow, latents, cond, num_inference_steps, guidance_scale, callback_on_step_end, "latent")
        if output_type == "latent":
            return LatentOutput(latents) if return_dict else (latents,)

        # Decode to a sparse SDF and extract the surface.
        with self.on_device(self.shape_vae) as vae:
            sdf = vae.decode(latents)
        bounds = torch.tensor([[-0.5] * 3, [0.5] * 3])
        grids = []
        for b in range(batch):
            sel = sdf.coords[:, 0] == b
            grids.append(SDFGrid(sdf.feats[sel, 0].float(), sdf.resolution, bounds, sdf.coords[sel, 1:]))
        if output_type == "sdf":
            return SDFOutput(grids) if return_dict else (grids,)
        meshes = [extract_surface(g).to("cpu") for g in grids]
        return MeshOutput(meshes) if return_dict else (meshes,)


class SparseFlowTexturePipeline(_SparseFlowBase):
    """Mesh + reference image -> textured asset (new UVs when the mesh has none, baked PBR maps)."""

    component_names = ("processor", "image_encoder", "texture_flow", "texture_decoder", "sampler", "background_remover")

    def __init__(self, processor, image_encoder, texture_flow, texture_decoder, sampler, background_remover=None):
        self.register_components(processor=processor, image_encoder=image_encoder, texture_flow=texture_flow,
                                 texture_decoder=texture_decoder, sampler=sampler, background_remover=background_remover)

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
        num_inference_steps: int = 25,
        guidance_scale: float = 3.0,
        generator: Optional[torch.Generator] = None,
        resolution: int = 64,
        texture_size: int = 1024,
        output_type: str = "asset",
        return_dict: bool = True,
        callback_on_step_end: Optional[Callback] = None,
    ):
        """
        Args:
            mesh: one mesh or a list; ``image`` must then be one image per mesh.
            resolution: voxel resolution of the PBR field generated on the surface.
            texture_size: side of the baked maps in pixels.
            output_type: ``"asset"`` or ``"latent"`` (per-voxel PBR latents as a SparseTensor).
        """
        if output_type not in ("asset", "latent"):
            raise ValueError(f"unknown output_type {output_type!r}")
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
        noise = randn_tensor((coords.shape[0], self.texture_flow.in_channels), generator, device, dtype)
        latents = SparseTensor(coords, noise, resolution, len(meshes))
        latents = self.denoise(self.texture_flow, latents, cond, num_inference_steps, guidance_scale, callback_on_step_end, "texture")
        if output_type == "latent":
            return LatentOutput(latents) if return_dict else (latents,)

        with self.on_device(self.texture_decoder) as dec:
            pbr = dec(latents)
        pbr = pbr.replace(pbr.feats.float()).to("cpu")
        assets = []
        for b, (m, n) in enumerate(zip(meshes, normalized)):
            out = m.to("cpu") if m.uvs is not None else uv_unwrap(m.to("cpu"))
            n_uv = normalize_to_unit_cube(out, 0.5, padding=1.0 / resolution)[0]

            def field(points: torch.Tensor, b=b) -> torch.Tensor:
                values, hit = sample_sparse_field(pbr, (points + 0.5) * resolution, batch_index=b)
                values[~hit] = 0.5
                return values

            tex, _ = bake_texture(n_uv, field, texture_size)
            material = Material(base_color=tex[..., :3], metallic=tex[..., 3:4], roughness=tex[..., 4:5])
            assets.append(Asset(out, material, self.provenance(texture_size=texture_size, voxel_resolution=resolution)))
        return AssetOutput(assets) if return_dict else (assets,)


class SparseFlowPipeline(_SparseFlowBase):
    """Image -> textured asset in one call: the shape pipeline followed by the texture pipeline."""

    component_names = ("processor", "image_encoder", "structure_flow", "latent_flow", "shape_vae",
                       "texture_flow", "texture_decoder", "sampler", "background_remover")

    def __init__(self, processor, image_encoder, structure_flow, latent_flow, shape_vae, texture_flow, texture_decoder, sampler,
                 background_remover=None):
        self.register_components(processor=processor, image_encoder=image_encoder, structure_flow=structure_flow,
                                 latent_flow=latent_flow, shape_vae=shape_vae, texture_flow=texture_flow,
                                 texture_decoder=texture_decoder, sampler=sampler, background_remover=background_remover)

    # The two stages as stand-alone pipelines sharing this pipeline's components.
    @property
    def shape_pipeline(self) -> SparseFlowShapePipeline:
        pipe = SparseFlowShapePipeline(**{k: getattr(self, k) for k in SparseFlowShapePipeline.component_names})
        pipe._offload_device, pipe._provenance = self._offload_device, self._provenance
        return pipe

    @property
    def texture_pipeline(self) -> SparseFlowTexturePipeline:
        pipe = SparseFlowTexturePipeline(**{k: getattr(self, k) for k in SparseFlowTexturePipeline.component_names})
        pipe._offload_device, pipe._provenance = self._offload_device, self._provenance
        return pipe

    @torch.no_grad()
    def __call__(
        self,
        image,
        num_inference_steps: int = 25,
        guidance_scale: float = 3.0,
        generator: Optional[torch.Generator] = None,
        resolution: int = 64,
        texture_size: int = 1024,
        return_dict: bool = True,
        callback_on_step_end: Optional[Callback] = None,
    ):
        common = dict(num_inference_steps=num_inference_steps, guidance_scale=guidance_scale, generator=generator,
                      callback_on_step_end=callback_on_step_end)
        meshes = self.shape_pipeline(image=image, **common).meshes
        images = image if isinstance(image, (list, tuple)) else [image] * len(meshes)
        assets = self.texture_pipeline(mesh=meshes, image=list(images), resolution=resolution, texture_size=texture_size, **common).assets
        return AssetOutput(assets) if return_dict else (assets,)
