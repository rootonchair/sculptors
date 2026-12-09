"""Hunyuan3D 2.1 shape: one image -> a mesh (no texture).

Port of ``Hunyuan3DDiTFlowMatchingPipeline`` from https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1 (``hy3dshape``).
A DiT with mixture-of-experts layers denoises 4096 latent tokens conditioned on DINOv2-large image tokens; the
shape VAE decodes the tokens to an occupancy field, which is sampled near its surface and turned into a mesh.

The network, the scheduler and the preprocessing follow the original. Surface extraction is the library's own
(``sample_field`` + surface nets): the original runs marching cubes on a dense 385^3 grid, so meshes agree in shape,
not vertex for vertex. The weights are under the Tencent Hunyuan 3D 2.1 community licence, which does not apply in
the European Union, the United Kingdom and South Korea.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Union

import numpy as np
import torch

from ...geom.field import sample_field
from ...utils.sdf import SDFGrid
from ...utils.torch_utils import randn_tensor
from ..outputs import ImageTo3DOutput
from ...schedulers import is_stock_euler
from ..pipeline_utils import ImageTo3DPipeline, Pipeline, per_stage
from .mesh_processor import Hunyuan3DMeshProcessor

Callback = Callable[["Pipeline", str, int, torch.Tensor, dict], Optional[dict]]


@dataclass
class Hunyuan3DOutput(ImageTo3DOutput):
    """
    Output of [`Hunyuan3DPipeline`].

    Args:
        meshes (`List[Mesh]`, *optional*):
            With `output_type="mesh"`: one [`Mesh`] per image, inside `[-1, 1]^3`, without texture.
        latents (`torch.Tensor`, *optional*):
            With `output_type="latent"`: the denoised latent tokens, of shape `(batch_size, 4096, 64)`.
        sdfs (`List[SDFGrid]`, *optional*):
            With `output_type="sdf"`: one sparse grid per image of the negated occupancy logits (negative inside),
            holding the cells near the surface.
    """

    sdfs: Optional[List[SDFGrid]] = None


class Hunyuan3DPipeline(ImageTo3DPipeline):
    """
    Pipeline for image-to-3D generation with the shape model of Hunyuan3D 2.1. It generates geometry, without
    texture.

    This pipeline inherits from [`ImageTo3DPipeline`]. Check [`Pipeline`] for the methods shared by all pipelines
    (loading, saving, moving between devices).

    Args:
        image_processor ([`Hunyuan3DImageProcessor`]):
            Recentres the object on white and prepares the image encoder's input.
        image_encoder (`transformers.Dinov2Model`):
            DINOv2-large. Its tokens, the class token included, condition the transformer.
        transformer ([`Hunyuan3DTransformer`]):
            The flow transformer that denoises the latent tokens.
        vae ([`Hunyuan3DShapeVAE`]):
            Decodes latent tokens to an occupancy field that can be queried at any point.
        scheduler ([`FlowMatchEulerScheduler`]):
            The schedule. With this scheduler and its default settings the steps are the original's, to the bit;
            another scheduler is stepped through.
        background_remover ([`BackgroundRemoverMixin`], *optional*):
            Gives images without an alpha channel their object mask, for example [`BiRefNet`].
    """

    _optional_components = ("background_remover",)
    output_types = ("mesh", "sdf", "latent")
    stages = ("shape",)

    def __init__(self, image_processor, image_encoder, transformer, vae, scheduler, background_remover=None):
        super().__init__()
        self.register_modules(image_processor=image_processor, image_encoder=image_encoder, transformer=transformer, vae=vae,
                              scheduler=scheduler, background_remover=background_remover)
        self.mesh_processor = Hunyuan3DMeshProcessor()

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

    @torch.no_grad()
    def encode_image(self, image) -> torch.Tensor:
        """
        The image tokens of one image or a batch: background removal, the processor, then DINOv2.

        Returns:
            `torch.Tensor` of shape `(batch_size, 1370, 1024)`: DINOv2's `last_hidden_state`, class token first.
        """
        images = self.image_processor.as_list(image)
        inputs = self.image_processor(images=images, masks=self.remove_background(images), return_tensors="pt",
                                      dtype=self.image_encoder.dtype, device=self.device)
        with self.on_device(self.image_encoder) as enc:
            out = enc(inputs.pixel_values.to(self.device))
        return getattr(out, "last_hidden_state", out)

    @torch.no_grad()
    def decode_latents(self, latents: torch.Tensor, resolution: int = 384, bounds: Union[float, Sequence[float]] = 1.01,
                       coarse_resolution: int = 48, query_chunk_size: int = 8000) -> List[SDFGrid]:
        """
        Decode latent tokens to grids of negated occupancy logits, sampled near the surface on the lattice of the
        original's dense grid (`resolution + 1` points per axis over `bounds`).

        Returns:
            `List[SDFGrid]`: One sparse grid per shape, negative inside.
        """
        grids = []
        with self.on_device(self.vae) as vae:
            for b in range(latents.shape[0]):
                tokens = vae.decode_latents(latents[b:b + 1].to(vae.device, vae.dtype))

                def field(points: torch.Tensor, tokens=tokens) -> torch.Tensor:
                    return -vae.query(tokens, points[None].to(vae.device), query_chunk_size)[0]

                device = vae.device if vae.device.type == "cuda" else "cpu"
                grids.append(sample_field(field, bounds, resolution, coarse_resolution, device=device))
        return grids

    def prepare_latents(self, batch_size: int, dtype: torch.dtype, device, generator=None,
                        latents: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        The starting noise of the latent tokens: `latents` when given, else drawn from `generator`.

        Returns:
            `torch.Tensor` of shape `(batch_size, num_latents, channels)`, on `device` in `dtype`.
        """
        if latents is None:
            latents = randn_tensor((batch_size, *self.vae.latent_shape), generator, device, dtype)
        return latents.to(device, dtype)

    @torch.no_grad()
    def __call__(
        self,
        image,
        *,
        num_inference_steps=None,
        guidance_scale=None,
        generator=None,
        latents: Optional[torch.Tensor] = None,
        resolution: int = 384,
        bounds: Union[float, Sequence[float]] = 1.01,
        output_type: str = "mesh",
        face_count: Optional[int] = None,
        return_dict: bool = True,
        callback_on_step_end: Optional[Callback] = None,
    ):
        """
        Generate a mesh from an image.

        Args:
            image (`PIL.Image.Image`, `np.ndarray`, `torch.Tensor` or a `list` of them):
                The image or images of the object. A list is generated as one batch. The alpha channel of an RGBA
                image is the object mask; other images get one from `background_remover` when the pipeline has one.
            num_inference_steps (`int` or `Dict[str, int]`, *optional*):
                `None` means 50, the original's. The number of transformer calls. As in the original, the schedule is `linspace(0, 1, steps)` with a
                final 1 appended, so the last call takes no step.
            guidance_scale (`float` or `Dict[str, float]`, *optional*):
                `None` means 5.0, the original's. The classifier-free guidance scale: `uncond + scale * (cond - uncond)`, with an all-zero image
                embedding as the unconditional input. The original applies it for any scale of 0 or more; here, as
                in the other pipelines, guidance is off at 1 and below.
            generator (`torch.Generator` or `List[torch.Generator]`, *optional*):
                The source of the starting noise.
            latents (`torch.Tensor`, *optional*):
                Starting noise of shape `(batch_size, 4096, 64)`, used in place of `generator`.
            resolution (`int`, *optional*, defaults to 384):
                The cells per axis of the lattice the field is sampled on, the original's `octree_resolution`.
            bounds (`float` or `Sequence[float]`, *optional*, defaults to 1.01):
                The half extent of the sampled cube, the original's `box_v`.
            output_type (`str`, *optional*, defaults to `"mesh"`):
                `"mesh"`, `"sdf"` (the grids before extraction) or `"latent"`.
            face_count (`int`, *optional*):
                Simplify each mesh to this many triangles. `None` keeps the extracted mesh.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return a [`~pipelines.hunyuan3d.pipeline_hunyuan3d.Hunyuan3DOutput`] or a tuple.
            callback_on_step_end (`Callable`, *optional*):
                Called after every step as `callback_on_step_end(pipe, "shape", step, timestep, {"latents": ...})`;
                it may return a dict with `latents` to replace them.

        Returns:
            [`~pipelines.hunyuan3d.pipeline_hunyuan3d.Hunyuan3DOutput`] or `tuple`: With `return_dict=False`, the
            tuple `(meshes, latents, sdfs)`.

        Examples:

        ```py
        >>> import torch
        >>> import sculptors as sc

        >>> pipe = sc.Pipeline.from_pretrained("sculptors-community/Hunyuan3D-2.1").to("cuda")
        >>> mesh = pipe(sc.load_image("object.png"), generator=torch.Generator("cuda").manual_seed(0)).meshes[0]
        >>> sc.export_to_glb(mesh, "object.glb")
        ```
        """
        self._interrupt = False
        if output_type not in self.output_types:
            raise ValueError(f"unknown output_type {output_type!r}")
        steps = per_stage(num_inference_steps, self.stages, "num_inference_steps").get("shape", 50)
        guidance_scale = per_stage(guidance_scale, self.stages, "guidance_scale").get("shape", 5.0)
        if isinstance(latents, dict):
            latents = per_stage(latents, self.stages, "latents").get("shape")
        cond = self.encode_image(image)
        batch, device = cond.shape[0], self.device
        dtype = self.transformer.dtype
        cond = cond.to(device, dtype)
        guided = guidance_scale > 1
        if guided:  # conditional first, then the all-zero unconditional embedding, as the original batches them
            cond = torch.cat([cond, torch.zeros_like(cond)])
        latents = self.prepare_latents(batch, dtype, device, generator, latents)

        # The model counts the other way from the library: its level is 0 at noise and 1 at data, it takes the level
        # in its dtype, and it predicts data - noise. With the stock scheduler the steps are the original's:
        # levels = linspace(0, 1, steps) in float32 and a final 1, so the last call takes no step. Any other scheduler
        # is stepped through, in the library's convention.
        exact = is_stock_euler(self.scheduler, shift=1.0)
        if exact:
            levels = torch.from_numpy(np.linspace(0, 1, steps)).to(torch.float32)
            timesteps = ((1 - levels) * 1000).to(device)
            levels = torch.cat([levels, torch.ones(1)]).to(device)
        else:
            self.scheduler.set_timesteps(steps, device=device)
            timesteps = self.scheduler.timesteps
        scale = self.scheduler.config.get("timestep_scale", 1000)
        with self.on_device(self.transformer) as model:
            for i, t in enumerate(self.progress_bar(timesteps, desc="shape")):
                if self.interrupt:  # set by a callback: stop sampling
                    break
                x = torch.cat([latents] * 2) if guided else latents
                if exact:  # the original: level * 1000 in float32, cast to the latents' dtype, then / 1000
                    level = torch.full((x.shape[0],), float(levels[i] * 1000), dtype=torch.float32, device=device)
                    level = level.to(latents.dtype) / 1000
                else:
                    level = (1 - t / scale).expand(x.shape[0]).to(latents.dtype)
                pred = model(x, level, cond, return_dict=False)[0]
                if guided:
                    cond_pred, uncond_pred = pred.chunk(2)
                    pred = uncond_pred + guidance_scale * (cond_pred - uncond_pred)
                if exact:
                    latents = (latents.float() + (levels[i + 1] - levels[i]) * pred).to(pred.dtype)
                else:  # the library's velocity is noise - data
                    latents = self.scheduler.step(-pred, t, latents).prev_sample
                if callback_on_step_end is not None:
                    out = callback_on_step_end(self, "shape", i, t, {"latents": latents}) or {}
                    latents = out.get("latents", latents)
        if output_type == "latent":
            out = Hunyuan3DOutput(latents=latents)
            return out if return_dict else out.to_tuple()

        grids = self.decode_latents(latents, resolution, bounds)
        results = self.mesh_processor.postprocess(grids, output_type=output_type, face_count=face_count)
        if output_type == "sdf":
            out = Hunyuan3DOutput(sdfs=results)
            return out if return_dict else out.to_tuple()
        for m in results:
            m.metadata = self.provenance(resolution=resolution)
        out = Hunyuan3DOutput(meshes=results)
        return out if return_dict else out.to_tuple()
