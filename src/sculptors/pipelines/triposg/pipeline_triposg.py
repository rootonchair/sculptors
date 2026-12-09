"""TripoSG: one image -> a high-resolution mesh (no texture).

Port of https://github.com/VAST-AI-Research/TripoSG (MIT). A rectified-flow
transformer denoises a set of 2048 latent tokens conditioned on DINOv2 image
tokens; the VAE decodes the tokens to an SDF that is queried on a lattice.

The network, scheduler and preprocessing follow the original. Surface extraction
is the library's own (``sample_field`` + surface nets): the original uses a
compiled dual marching cubes, so meshes agree in shape, not vertex for vertex.
"""

from __future__ import annotations

from typing import Callable, List, Optional, Sequence, Union

import torch

from dataclasses import dataclass

from ...geom.field import sample_field
from ...schedulers.guidance import classifier_free_guidance
from ...utils.sdf import SDFGrid
from ...utils.torch_utils import randn_tensor
from ..outputs import ImageTo3DOutput
from ..pipeline_utils import ImageTo3DPipeline, Pipeline, per_stage
from .mesh_processor import TripoSGMeshProcessor

Callback = Callable[["Pipeline", str, int, torch.Tensor, dict], Optional[dict]]


@dataclass
class TripoSGOutput(ImageTo3DOutput):
    """
    Output of [`TripoSGPipeline`].

    Args:
        meshes (`List[Mesh]`, *optional*):
            With `output_type="mesh"`: one [`Mesh`] per image, inside `[-1, 1]^3`, without texture.
        latents (`torch.Tensor`, *optional*):
            With `output_type="latent"`: the denoised latent tokens, of shape `(batch_size, num_tokens, 64)`.
        sdfs (`List[SDFGrid]`, *optional*):
            With `output_type="sdf"`: one sparse signed distance grid per image, negative inside, holding the
            cells near the surface. Extract a surface from it with `sculptors.geom.extract_surface`.
    """

    sdfs: Optional[List[SDFGrid]] = None


class TripoSGPipeline(ImageTo3DPipeline):
    """
    Pipeline for image-to-3D generation with TripoSG. It generates geometry, without texture.

    A rectified-flow transformer denoises a set of latent tokens conditioned on DINOv2 image tokens. The VAE
    decodes the tokens to a signed distance field, which is sampled on a lattice near the surface and turned
    into a mesh.

    This pipeline inherits from [`ImageTo3DPipeline`]. Check [`Pipeline`] for the methods shared by all pipelines
    (loading, saving, moving between devices).

    Args:
        image_processor ([`TripoSGImageProcessor`]):
            Crops the image to the object, puts it on white and normalises it for the image encoder.
        image_encoder (`transformers.Dinov2Model`):
            The image encoder. Its tokens condition the transformer through cross-attention.
        transformer ([`TripoSGTransformer`]):
            The flow transformer that denoises the latent tokens.
        vae ([`TripoSGVAE`]):
            Decodes latent tokens to a signed distance field that can be queried at any point.
        scheduler ([`FlowMatchEulerScheduler`]):
            The scheduler used with `transformer`.
        background_remover ([`BackgroundRemoverMixin`], *optional*):
            Gives images without an alpha channel their object mask, for example [`BiRefNet`]. Without it, pass
            RGBA cut-outs.
    """

    _optional_components = ("background_remover",)
    output_types = ("mesh", "sdf", "latent")
    stages = ("shape",)

    def __init__(self, image_processor, image_encoder, transformer, vae, scheduler, background_remover=None):
        super().__init__()
        self.register_modules(image_processor=image_processor, image_encoder=image_encoder, transformer=transformer, vae=vae,
                                 scheduler=scheduler, background_remover=background_remover)
        self.mesh_processor = TripoSGMeshProcessor()  # field to finished mesh; built here, not loaded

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

    @torch.no_grad()
    def decode_latents(self, latents: torch.Tensor, resolution: int = 512, bounds: Union[float, Sequence[float]] = 1.005,
                       coarse_resolution: int = 64, query_chunk_size: Optional[int] = None) -> List[SDFGrid]:
        """
        Decode latent tokens to signed distance grids, sampling the field only near the surface.

        On CUDA the lattice is built and queried on the GPU, 65,536 points at a time (about 2 GB in float16, 4 GB in
        float32). Elsewhere it is built on the CPU and queried 16,384 points at a time.

        Args:
            latents (`torch.Tensor`):
                Latent tokens of shape `(batch_size, num_tokens, 64)`.
            resolution (`int`, *optional*, defaults to 512):
                The number of cells per axis of the lattice.
            bounds (`float` or `Sequence[float]`, *optional*, defaults to 1.005):
                The half extent of the sampled cube, or its six bounds.
            coarse_resolution (`int`, *optional*, defaults to 64):
                The resolution of the first, dense pass that finds where the surface is.
            query_chunk_size (`int`, *optional*):
                The number of points per query of the VAE. Defaults to 65,536 on CUDA and 16,384 elsewhere.

        Returns:
            `List[SDFGrid]`: One sparse grid per shape, negative inside.
        """
        grids = []
        with self.on_device(self.vae) as vae:
            on_cuda = vae.device.type == "cuda"
            query_chunk_size = query_chunk_size or (65_536 if on_cuda else 16_384)
            for b in range(latents.shape[0]):
                tokens = vae.decode_latents(latents[b:b + 1].to(vae.device, vae.dtype))

                def field(points: torch.Tensor) -> torch.Tensor:
                    return vae.query(tokens, points[None], query_chunk_size)[0]

                grids.append(sample_field(field, bounds, resolution, coarse_resolution, device=vae.device if on_cuda else "cpu"))
        return grids

    def prepare_latents(self, batch_size: int, num_tokens: int, dtype: torch.dtype, device, generator=None,
                        latents: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        The starting noise of the latent tokens: `latents` when given, else drawn from `generator`.

        Returns:
            `torch.Tensor` of shape `(batch_size, num_tokens, in_channels)`, on `device` in `dtype`.
        """
        if latents is None:
            latents = randn_tensor((batch_size, num_tokens, self.transformer.in_channels), generator, device, dtype)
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
        num_tokens: int = 2048,
        resolution: int = 512,
        bounds: Union[float, Sequence[float]] = 1.005,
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
                image is used as the object mask; other images get a mask from `background_remover` when the
                pipeline has one, and are otherwise used whole, with a warning.
            num_inference_steps (`int` or `Dict[str, int]`, *optional*):
                `None` means 50, the original's. The number of denoising steps. A dict `{"shape": n}` is accepted for uniformity with multi-stage
                pipelines.
            guidance_scale (`float` or `Dict[str, float]`, *optional*):
                `None` means 7.0, the original's. The classifier-free guidance scale. Guidance is on when it is above 1, and each step then calls the
                transformer on a doubled batch.
            generator (`torch.Generator` or `List[torch.Generator]`, *optional*):
                The source of the starting noise. A list gives one generator per image. Noise is drawn on the
                generator's device, the CPU by default, so a seed gives the same noise on every device.
            latents (`torch.Tensor`, *optional*):
                Starting noise of shape `(batch_size, num_tokens, 64)`, used in place of `generator`.
            num_tokens (`int`, *optional*, defaults to 2048):
                The number of latent tokens. The released model was trained with 2048.
            resolution (`int`, *optional*, defaults to 512):
                The number of cells per axis of the lattice the field is sampled on. 512 is the original's setting;
                256 extracts faster, uses less memory and is enough for a preview.
            bounds (`float` or `Sequence[float]`, *optional*, defaults to 1.005):
                The half extent of the sampled cube. The model's shapes lie in `[-1, 1]^3`.
            output_type (`str`, *optional*, defaults to `"mesh"`):
                `"mesh"` returns meshes, `"sdf"` the signed distance grids before surface extraction, and `"latent"`
                the denoised latents with nothing decoded.
            face_count (`int`, *optional*):
                Simplify each mesh to this many triangles. `None` keeps the extracted mesh, which has one to two
                million triangles at resolution 512.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return a [`~pipelines.triposg.pipeline_triposg.TripoSGOutput`] or a tuple.
            callback_on_step_end (`Callable`, *optional*):
                A function called after every step of every sampling as
                `callback_on_step_end(pipe, stage, step, timestep, callback_kwargs)`, where `stage` is the name of
                the sampling, `step` its step index (restarting at 0 for each sampling) and `callback_kwargs` a dict
                with the current `latents`. It may return a dict with `latents` to replace them.
                The stage is always `"shape"`.

        Returns:
            [`~pipelines.triposg.pipeline_triposg.TripoSGOutput`] or `tuple`:
            With `return_dict=True`, an output whose `meshes`, `sdfs` or `latents` field is filled according to
            `output_type`. Otherwise the tuple `(meshes, latents, sdfs)`.

        Examples:

        ```py
        >>> import PIL.Image
        >>> import torch
        >>> import sculptors as sc

        >>> pipe = sc.Pipeline.from_pretrained("sculptors-community/TripoSG", dtype=torch.float16).to("cuda")
        >>> image = PIL.Image.open("object.png")  # an RGBA cut-out
        >>> mesh = pipe(image=image, generator=torch.Generator("cpu").manual_seed(0)).meshes[0]
        >>> sc.export_to_glb(mesh, "object.glb")
        ```
        """
        self._interrupt = False
        if output_type not in self.output_types:
            raise ValueError(f"unknown output_type {output_type!r}")
        num_inference_steps = per_stage(num_inference_steps, self.stages, "num_inference_steps").get("shape", 50)
        guidance_scale = per_stage(guidance_scale, self.stages, "guidance_scale").get("shape", 7.0)
        if isinstance(latents, dict):
            latents = per_stage(latents, self.stages, "latents").get("shape")
        cond = self.encode_image(image)
        batch, device = cond.shape[0], self.device
        guided = guidance_scale > 1
        if guided:  # the unconditional branch is an all-zero image embedding
            cond = torch.cat([torch.zeros_like(cond), cond])

        latents = self.prepare_latents(batch, num_tokens, cond.dtype, device, generator, latents)
        self.scheduler.set_timesteps(num_inference_steps, device=device)
        with self.on_device(self.transformer) as model:
            for i, t in enumerate(self.progress_bar(self.scheduler.timesteps, desc="shape")):
                if self.interrupt:  # set by a callback: stop sampling
                    break
                pred = model(torch.cat([latents] * 2) if guided else latents, t, cond, return_dict=False)[0]
                if guided:
                    uncond, pred = pred.chunk(2)
                    pred = classifier_free_guidance(pred, uncond, guidance_scale)
                latents = self.scheduler.step(pred, t, latents).prev_sample
                if callback_on_step_end is not None:
                    out = callback_on_step_end(self, "shape", i, t, {"latents": latents}) or {}
                    latents = out.get("latents", latents)
        if output_type == "latent":
            out = TripoSGOutput(latents=latents)
            return out if return_dict else out.to_tuple()

        grids = self.decode_latents(latents, resolution, bounds)
        results = self.mesh_processor.postprocess(grids, output_type=output_type, face_count=face_count)
        if output_type == "sdf":
            out = TripoSGOutput(sdfs=results)
            return out if return_dict else out.to_tuple()
        meshes = results
        for m in meshes:
            m.metadata = self.provenance(resolution=resolution)
        out = TripoSGOutput(meshes=meshes)
        return out if return_dict else out.to_tuple()
