"""Hunyuan3D 2.0 shape: one image (or, for 2mv, several views of one object) -> a mesh (no texture).

Port of ``Hunyuan3DDiTFlowMatchingPipeline`` from https://github.com/Tencent-Hunyuan/Hunyuan3D-2 (``hy3dgen``) for
the shape models of Hunyuan3D 2.0, 2mini and 2mv and their fast (guidance-distilled) and turbo (guidance- and
step-distilled) variants. The VAE, the preprocessing and the mesh extraction are those of Hunyuan3D 2.1
([`Hunyuan3DPipeline`]); the transformer is [`Hunyuan3D2Transformer`], conditioned on DINOv2-giant tokens.

The schedule, the guidance and the precision (float16) follow the original. FlashVDM's adaptive selection of
latent tokens per region is not ported: it trades exactness for speed, and the library already samples the field
near its surface only. Its turbo VAEs are supported. The weights are under the Tencent Hunyuan 3D 2.0 community
licence, which does not apply in the European Union, the United Kingdom and South Korea.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import torch

from ...schedulers import is_stock_euler
from ...schedulers.scheduling_flow_match_consistency import FlowMatchConsistencyScheduler
from ...utils.torch_utils import randn_tensor
from ...geom.field import sample_field
from ...utils.sdf import SDFGrid
from ..pipeline_utils import ImageTo3DPipeline, per_stage
from .mesh_processor import Hunyuan3DMeshProcessor
from .pipeline_hunyuan3d import Callback, Hunyuan3DOutput

VIEWS = ("front", "left", "back", "right")  # the original's view order: front, then clockwise by 90 degrees


class Hunyuan3D2Pipeline(ImageTo3DPipeline):
    """
    Pipeline for image-to-3D generation with the shape models of Hunyuan3D 2.0 and 2mini, and their fast and turbo
    variants. It generates geometry, without texture.

    The variant is read from the components: a transformer with `guidance_embed` takes the guidance scale as an
    input instead of being guided by two passes (fast, turbo); a [`FlowMatchConsistencyScheduler`] samples in few
    steps (turbo, 5 by default). The components, the preprocessing and the mesh extraction are those of
    [`Hunyuan3DPipeline`].

    Args:
        image_processor ([`Hunyuan3DImageProcessor`]):
            Recentres the object on white and prepares the image encoder's input.
        image_encoder (`transformers.Dinov2Model`):
            DINOv2-giant. Its tokens, the class token included, condition the transformer.
        transformer ([`Hunyuan3D2Transformer`]):
            The flow transformer.
        vae ([`Hunyuan3DShapeVAE`]):
            Decodes latent tokens to an occupancy field.
        scheduler ([`FlowMatchEulerScheduler`] or [`FlowMatchConsistencyScheduler`]):
            The schedule: the original's even schedule, or the turbo models' few-step grid; with these two and their
            default settings the steps are the original's, to the bit. Another scheduler is stepped through.
        background_remover ([`BackgroundRemoverMixin`], *optional*):
            Gives images without an alpha channel their object mask, for example [`BiRefNet`].
    """

    _optional_components = ("background_remover",)
    output_types = ("mesh", "sdf", "latent")
    stages = ("shape",)

    # Copied from sculptors.pipelines.hunyuan3d.pipeline_hunyuan3d.Hunyuan3DPipeline.__init__
    def __init__(self, image_processor, image_encoder, transformer, vae, scheduler, background_remover=None):
        super().__init__()
        self.register_modules(image_processor=image_processor, image_encoder=image_encoder, transformer=transformer, vae=vae,
                              scheduler=scheduler, background_remover=background_remover)
        self.mesh_processor = Hunyuan3DMeshProcessor()

    # Copied from sculptors.pipelines.hunyuan3d.pipeline_hunyuan3d.Hunyuan3DPipeline.remove_background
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

    # Copied from sculptors.pipelines.hunyuan3d.pipeline_hunyuan3d.Hunyuan3DPipeline.encode_image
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

    # Copied from sculptors.pipelines.hunyuan3d.pipeline_hunyuan3d.Hunyuan3DPipeline.decode_latents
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

    # Copied from sculptors.pipelines.hunyuan3d.pipeline_hunyuan3d.Hunyuan3DPipeline.prepare_latents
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

    def default_steps(self) -> int:
        """The original's step count for this variant: 5 for the turbo models, 50 otherwise."""
        return 5 if isinstance(self.scheduler, FlowMatchConsistencyScheduler) else 50

    def _levels(self, steps: int) -> torch.Tensor:
        """The original's levels, 0 (noise) to 1 (data), with a final 1: the last call takes no step."""
        if isinstance(self.scheduler, FlowMatchConsistencyScheduler):
            return self.scheduler.data_levels(steps)
        return torch.cat([torch.from_numpy(np.linspace(0, 1, steps)).to(torch.float32), torch.ones(1)])

    def _unconditional(self, cond: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(cond)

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
                The image or images of the object; a list is generated as one batch. For [`Hunyuan3D2MVPipeline`],
                a dict of views (or a list of dicts), see there. The alpha channel of an RGBA image is the object
                mask; other images get one from `background_remover` when the pipeline has one.
            num_inference_steps (`int` or `Dict[str, int]`, *optional*):
                The number of transformer calls: 50 by default, 5 for the turbo models. As in the original, the last
                call takes no step.
            guidance_scale (`float` or `Dict[str, float]`, *optional*):
                `None` means 5.0, the original's. For the guidance-distilled models (fast, turbo), the scale given to the transformer. For the others,
                classifier-free guidance `uncond + scale * (cond - uncond)` with an all-zero image embedding, off at
                1 and below.
            generator (`torch.Generator` or `List[torch.Generator]`, *optional*):
                The source of the starting noise.
            latents (`torch.Tensor`, *optional*):
                Starting noise of shape `(batch_size, num_latents, 64)`, used in place of `generator`.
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
        >>> import sculptors as sc

        >>> pipe = sc.Pipeline.from_pretrained("sculptors-community/Hunyuan3D-2mini-Turbo").to("cuda")
        >>> mesh = pipe(sc.load_image("object.png")).meshes[0]  # 5 steps: the turbo model's default
        >>> views = {"front": sc.load_image("front.png"), "left": sc.load_image("left.png")}
        >>> mv = sc.Pipeline.from_pretrained("sculptors-community/Hunyuan3D-2mv").to("cuda")
        >>> mesh = mv(views).meshes[0]  # Hunyuan3D2MVPipeline takes a dict of views
        ```
        """
        self._interrupt = False
        if output_type not in self.output_types:
            raise ValueError(f"unknown output_type {output_type!r}")
        steps = per_stage(num_inference_steps, self.stages, "num_inference_steps").get("shape") or self.default_steps()
        guidance_scale = per_stage(guidance_scale, self.stages, "guidance_scale").get("shape", 5.0)
        if isinstance(latents, dict):
            latents = per_stage(latents, self.stages, "latents").get("shape")
        cond = self.encode_image(image)
        batch, device = cond.shape[0], self.device
        dtype = self.transformer.dtype
        cond = cond.to(device, dtype)
        distilled = bool(self.transformer.config.guidance_embed)
        guided = not distilled and guidance_scale > 1
        if guided:  # conditional first, then the all-zero unconditional embedding, as the original batches them
            cond = torch.cat([cond, self._unconditional(cond)])
        guidance = torch.tensor([guidance_scale] * batch, device=device, dtype=dtype) if distilled else None
        latents = self.prepare_latents(batch, dtype, device, generator, latents)

        # The model counts the other way from the library: its level is 0 at noise and 1 at data, it takes the level
        # in its dtype, and it predicts data - noise. With the stock schedulers (Euler with its default settings, or
        # the turbo models' consistency grid) the steps are the original's: sample + (next - level) * prediction in
        # float32, the product in the prediction's dtype. Any other scheduler is stepped through, in the library's
        # convention.
        exact = isinstance(self.scheduler, FlowMatchConsistencyScheduler) or is_stock_euler(self.scheduler, shift=1.0)
        if exact:
            levels = self._levels(steps)
            model_times = (levels[:-1] * 1000).tolist()  # the original's timesteps
            timesteps = ((1 - levels[:-1]) * 1000).to(device)
            if not isinstance(self.scheduler, FlowMatchConsistencyScheduler):
                # The original's turbo scheduler keeps its levels on the CPU: a CPU scalar times a float16 CUDA tensor
                # is computed in float32. Its other scheduler moves them to the device, where the step is rounded to
                # float16.
                levels = levels.to(device)
        else:
            self.scheduler.set_timesteps(steps, device=device)
            timesteps = self.scheduler.timesteps
        scale = self.scheduler.config.get("timestep_scale", 1000)
        with self.on_device(self.transformer) as model:
            for i, t in enumerate(self.progress_bar(timesteps, desc="shape")):
                if self.interrupt:  # set by a callback: stop sampling
                    break
                x = torch.cat([latents] * 2) if guided else latents
                if exact:
                    level = torch.full((x.shape[0],), model_times[i], dtype=torch.float32, device=device).to(latents.dtype) / 1000
                else:
                    level = (1 - t / scale).expand(x.shape[0]).to(latents.dtype)
                pred = model(x, level, cond, guidance=guidance, return_dict=False)[0]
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
            m.metadata = self.provenance(resolution=resolution, num_inference_steps=steps)
        out = Hunyuan3DOutput(meshes=results)
        return out if return_dict else out.to_tuple()


def view_embedding(dim: int, views: int = 4) -> torch.Tensor:
    """The original's view embedding: the 1D sine-cosine table of `views` positions (sines first), in float64 cast to
    float32. Returns `(views, dim)`."""
    omega = 1.0 / 10000 ** (np.arange(dim // 2, dtype=np.float64) / (dim / 2.0))
    out = np.einsum("m,d->md", np.arange(views, dtype=np.float32).reshape(-1), omega)
    return torch.from_numpy(np.concatenate([np.sin(out), np.cos(out)], axis=1)).float()


class Hunyuan3D2MVPipeline(ImageTo3DPipeline):
    """
    Pipeline for multi-view image-to-3D generation with Hunyuan3D 2mv and its fast and turbo variants: several views
    of one object in, one mesh out.

    The views are a dict with any of the keys `"front"`, `"left"`, `"back"` and `"right"` (the front turned by 90,
    180 and 270 degrees clockwise). Each view is preprocessed and encoded as in [`Hunyuan3D2Pipeline`]; a fixed
    sine-cosine embedding of its position is added to its tokens, and the tokens of the views are concatenated.
    A list of such dicts is generated as one batch; every object needs the same views.

    Args:
        image_processor ([`Hunyuan3DImageProcessor`]):
            Recentres each view on white and prepares the image encoder's input.
        image_encoder (`transformers.Dinov2Model`):
            DINOv2-giant. Its tokens, the class token included, condition the transformer.
        transformer ([`Hunyuan3D2Transformer`]):
            The flow transformer.
        vae ([`Hunyuan3DShapeVAE`]):
            Decodes latent tokens to an occupancy field.
        scheduler ([`FlowMatchEulerScheduler`] or [`FlowMatchConsistencyScheduler`]):
            The schedule, as in [`Hunyuan3D2Pipeline`].
        background_remover ([`BackgroundRemoverMixin`], *optional*):
            Gives views without an alpha channel their object mask, for example [`BiRefNet`].

    Examples:

    ```py
    >>> import sculptors as sc

    >>> pipe = sc.Pipeline.from_pretrained("sculptors-community/Hunyuan3D-2mv").to("cuda")
    >>> views = {"front": sc.load_image("front.png"), "left": sc.load_image("left.png"), "back": sc.load_image("back.png")}
    >>> mesh = pipe(views).meshes[0]
    >>> to_3d = sc.pipeline("image-to-3d", pipe)
    >>> mesh = to_3d({"front": "front.png", "back": "back.png"})  # paths are opened
    ```
    """

    _optional_components = ("background_remover",)
    output_types = ("mesh", "sdf", "latent")
    stages = ("shape",)

    # Copied from sculptors.pipelines.hunyuan3d.pipeline_hunyuan3d2.Hunyuan3D2Pipeline.__init__
    def __init__(self, image_processor, image_encoder, transformer, vae, scheduler, background_remover=None):
        super().__init__()
        self.register_modules(image_processor=image_processor, image_encoder=image_encoder, transformer=transformer, vae=vae,
                              scheduler=scheduler, background_remover=background_remover)
        self.mesh_processor = Hunyuan3DMeshProcessor()

    # Copied from sculptors.pipelines.hunyuan3d.pipeline_hunyuan3d2.Hunyuan3D2Pipeline.remove_background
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

    # Copied from sculptors.pipelines.hunyuan3d.pipeline_hunyuan3d.Hunyuan3DPipeline.encode_image with encode_image->encode_views
    @torch.no_grad()
    def encode_views(self, image) -> torch.Tensor:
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

    # Copied from sculptors.pipelines.hunyuan3d.pipeline_hunyuan3d2.Hunyuan3D2Pipeline.decode_latents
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

    # Copied from sculptors.pipelines.hunyuan3d.pipeline_hunyuan3d.Hunyuan3DPipeline.prepare_latents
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

    # Copied from sculptors.pipelines.hunyuan3d.pipeline_hunyuan3d2.Hunyuan3D2Pipeline.default_steps
    def default_steps(self) -> int:
        """The original's step count for this variant: 5 for the turbo models, 50 otherwise."""
        return 5 if isinstance(self.scheduler, FlowMatchConsistencyScheduler) else 50

    # Copied from sculptors.pipelines.hunyuan3d.pipeline_hunyuan3d2.Hunyuan3D2Pipeline._levels
    def _levels(self, steps: int) -> torch.Tensor:
        """The original's levels, 0 (noise) to 1 (data), with a final 1: the last call takes no step."""
        if isinstance(self.scheduler, FlowMatchConsistencyScheduler):
            return self.scheduler.data_levels(steps)
        return torch.cat([torch.from_numpy(np.linspace(0, 1, steps)).to(torch.float32), torch.ones(1)])

    # Copied from sculptors.pipelines.hunyuan3d.pipeline_hunyuan3d2.Hunyuan3D2Pipeline._unconditional
    def _unconditional(self, cond: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(cond)

    # Copied from sculptors.pipelines.hunyuan3d.pipeline_hunyuan3d2.Hunyuan3D2Pipeline.__call__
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
                The image or images of the object; a list is generated as one batch. For [`Hunyuan3D2MVPipeline`],
                a dict of views (or a list of dicts), see there. The alpha channel of an RGBA image is the object
                mask; other images get one from `background_remover` when the pipeline has one.
            num_inference_steps (`int` or `Dict[str, int]`, *optional*):
                The number of transformer calls: 50 by default, 5 for the turbo models. As in the original, the last
                call takes no step.
            guidance_scale (`float` or `Dict[str, float]`, *optional*):
                `None` means 5.0, the original's. For the guidance-distilled models (fast, turbo), the scale given to the transformer. For the others,
                classifier-free guidance `uncond + scale * (cond - uncond)` with an all-zero image embedding, off at
                1 and below.
            generator (`torch.Generator` or `List[torch.Generator]`, *optional*):
                The source of the starting noise.
            latents (`torch.Tensor`, *optional*):
                Starting noise of shape `(batch_size, num_latents, 64)`, used in place of `generator`.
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
        >>> import sculptors as sc

        >>> pipe = sc.Pipeline.from_pretrained("sculptors-community/Hunyuan3D-2mini-Turbo").to("cuda")
        >>> mesh = pipe(sc.load_image("object.png")).meshes[0]  # 5 steps: the turbo model's default
        >>> views = {"front": sc.load_image("front.png"), "left": sc.load_image("left.png")}
        >>> mv = sc.Pipeline.from_pretrained("sculptors-community/Hunyuan3D-2mv").to("cuda")
        >>> mesh = mv(views).meshes[0]  # Hunyuan3D2MVPipeline takes a dict of views
        ```
        """
        self._interrupt = False
        if output_type not in self.output_types:
            raise ValueError(f"unknown output_type {output_type!r}")
        steps = per_stage(num_inference_steps, self.stages, "num_inference_steps").get("shape") or self.default_steps()
        guidance_scale = per_stage(guidance_scale, self.stages, "guidance_scale").get("shape", 5.0)
        if isinstance(latents, dict):
            latents = per_stage(latents, self.stages, "latents").get("shape")
        cond = self.encode_image(image)
        batch, device = cond.shape[0], self.device
        dtype = self.transformer.dtype
        cond = cond.to(device, dtype)
        distilled = bool(self.transformer.config.guidance_embed)
        guided = not distilled and guidance_scale > 1
        if guided:  # conditional first, then the all-zero unconditional embedding, as the original batches them
            cond = torch.cat([cond, self._unconditional(cond)])
        guidance = torch.tensor([guidance_scale] * batch, device=device, dtype=dtype) if distilled else None
        latents = self.prepare_latents(batch, dtype, device, generator, latents)

        # The model counts the other way from the library: its level is 0 at noise and 1 at data, it takes the level
        # in its dtype, and it predicts data - noise. With the stock schedulers (Euler with its default settings, or
        # the turbo models' consistency grid) the steps are the original's: sample + (next - level) * prediction in
        # float32, the product in the prediction's dtype. Any other scheduler is stepped through, in the library's
        # convention.
        exact = isinstance(self.scheduler, FlowMatchConsistencyScheduler) or is_stock_euler(self.scheduler, shift=1.0)
        if exact:
            levels = self._levels(steps)
            model_times = (levels[:-1] * 1000).tolist()  # the original's timesteps
            timesteps = ((1 - levels[:-1]) * 1000).to(device)
            if not isinstance(self.scheduler, FlowMatchConsistencyScheduler):
                # The original's turbo scheduler keeps its levels on the CPU: a CPU scalar times a float16 CUDA tensor
                # is computed in float32. Its other scheduler moves them to the device, where the step is rounded to
                # float16.
                levels = levels.to(device)
        else:
            self.scheduler.set_timesteps(steps, device=device)
            timesteps = self.scheduler.timesteps
        scale = self.scheduler.config.get("timestep_scale", 1000)
        with self.on_device(self.transformer) as model:
            for i, t in enumerate(self.progress_bar(timesteps, desc="shape")):
                if self.interrupt:  # set by a callback: stop sampling
                    break
                x = torch.cat([latents] * 2) if guided else latents
                if exact:
                    level = torch.full((x.shape[0],), model_times[i], dtype=torch.float32, device=device).to(latents.dtype) / 1000
                else:
                    level = (1 - t / scale).expand(x.shape[0]).to(latents.dtype)
                pred = model(x, level, cond, guidance=guidance, return_dict=False)[0]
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
            m.metadata = self.provenance(resolution=resolution, num_inference_steps=steps)
        out = Hunyuan3DOutput(meshes=results)
        return out if return_dict else out.to_tuple()



    def _views(self, image) -> List[Dict[str, object]]:
        items = image if isinstance(image, (list, tuple)) else [image]
        if not all(isinstance(views, dict) for views in items):
            raise TypeError("Hunyuan3D 2mv takes views: a dict {'front': image, 'left': ..., 'back': ..., 'right': ...} or a list of them")
        for views in items:
            unknown = set(views) - set(VIEWS)
            if unknown or not views:
                raise ValueError(f"views must be some of {VIEWS}, got {sorted(views)}")
        if len({tuple(sorted(views)) for views in items}) > 1:
            raise ValueError("every object of a batch needs the same views")
        return list(items)

    @torch.no_grad()
    def encode_image(self, image) -> torch.Tensor:
        """
        The image tokens of the views of one object, or of a batch of objects with the same views.

        Args:
            image (`dict` or `List[dict]`):
                The views of each object, by name.

        Returns:
            `torch.Tensor` of shape `(batch_size, num_views * 1370, 1536)`: per view, in the order front, left,
            back, right, DINOv2's tokens plus the view's embedding.
        """
        objects = self._views(image)
        names = [v for v in VIEWS if v in objects[0]]
        flat = [views[name] for views in objects for name in names]
        tokens = self.encode_views(flat)  # (batch * views, n, dim)
        n, dim = tokens.shape[1:]
        table = view_embedding(dim)[[VIEWS.index(v) for v in names]].to(tokens.device, tokens.dtype)
        tokens = tokens.view(len(objects), len(names), n, dim) + table[None, :, None, :]
        return tokens.reshape(len(objects), len(names) * n, dim)
