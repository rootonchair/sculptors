"""TripoSG: one image -> a high-resolution mesh (no texture).

Port of https://github.com/VAST-AI-Research/TripoSG (MIT). A rectified-flow
transformer denoises a set of 2048 latent tokens conditioned on DINOv2 image
tokens; the VAE decodes the tokens to an SDF that is queried on a lattice.

The network, sampler and preprocessing follow the original. Surface extraction
is the library's own (``sample_field`` + surface nets): the original uses a
compiled dual marching cubes, so meshes agree in shape, not vertex for vertex.
"""

from __future__ import annotations

from typing import Callable, List, Optional, Sequence, Union

import torch

from dataclasses import dataclass

from ...geom.extract import extract_surface
from ...geom.field import sample_field
from ...geom.simplify import decimate
from ...samplers.guidance import classifier_free_guidance
from ...utils.sdf import SDFGrid
from ...utils.torch_utils import randn_tensor
from ..image_conditioning import ImageConditionMixin
from ..outputs import ImageTo3DOutput
from ..pipeline_utils import ImageTo3DPipeline, Pipeline, per_stage

Callback = Callable[["Pipeline", str, int, torch.Tensor, dict], Optional[dict]]


@dataclass
class TripoSGOutput(ImageTo3DOutput):
    """``sdfs`` with ``output_type="sdf"``: one sparse ``SDFGrid`` per image, to extract the surface yourself."""

    sdfs: Optional[List[SDFGrid]] = None


class TripoSGPipeline(ImageConditionMixin, ImageTo3DPipeline):
    """Image -> mesh.

    Components: ``processor`` (``TripoSGImageProcessor``), ``image_encoder``
    (DINOv2 from ``transformers``), ``transformer``, ``vae``, ``sampler`` and an
    optional ``background_remover``. Without a remover, pass an RGBA cut-out.
    """

    component_names = ("processor", "image_encoder", "transformer", "vae", "sampler", "background_remover")
    optional_components = ("background_remover",)
    output_types = ("mesh", "sdf", "latent")
    stages = ("shape",)

    def __init__(self, processor, image_encoder, transformer, vae, sampler, background_remover=None):
        self.register_components(processor=processor, image_encoder=image_encoder, transformer=transformer, vae=vae,
                                 sampler=sampler, background_remover=background_remover)

    @torch.no_grad()
    def decode_latents(self, latents: torch.Tensor, resolution: int = 512, bounds: Union[float, Sequence[float]] = 1.005,
                       coarse_resolution: int = 64, query_chunk_size: Optional[int] = None) -> List[SDFGrid]:
        """Latents (B, T, C) -> one sparse SDFGrid per shape (negative inside).

        On CUDA the lattice is built and queried on the GPU, 65,536 points at a time (about 2 GB in
        float16, 4 GB in float32). Elsewhere it is built on the CPU and queried 16,384 points at a time.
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

    @torch.no_grad()
    def __call__(
        self,
        image,
        *,
        num_inference_steps=50,
        guidance_scale=7.0,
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
        Args:
            image: PIL image, array, tensor, or a list of them. RGBA images use their alpha as the object mask.
            num_inference_steps, guidance_scale: of the one sampling (a ``{"shape": ...}`` dict is accepted too).
            generator: one generator, or one per image.
            latents: starting noise (B, num_tokens, C) instead of drawing it from ``generator``
                (or ``{"shape": ...}``).
            num_tokens: number of latent tokens; the released model was trained with 2048.
            resolution: cells per axis of the lattice the SDF is sampled on. 512 as in the original;
                256 is several times faster and enough for a preview.
            bounds: half extent of the sampled cube; the model's shapes live in [-1, 1]^3.
            output_type: ``"mesh"``, ``"sdf"`` (sparse ``SDFGrid`` s in ``.sdfs``) or ``"latent"``.
            face_count: simplify each mesh to this many triangles. None keeps the extracted mesh, 1-2 million
                triangles at resolution 512.
            callback_on_step_end: ``fn(pipe, stage, step, timestep, {"latents"})``; may return ``{"latents": ...}``.

        The mesh is in the model's own frame, inside [-1, 1]^3, which is what the original writes to its GLB.
        """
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

        if latents is None:
            latents = randn_tensor((batch, num_tokens, self.transformer.in_channels), generator, device, cond.dtype)
        latents = latents.to(device, cond.dtype)
        self.sampler.set_timesteps(num_inference_steps, device=device)
        with self.on_device(self.transformer) as model:
            for i, t in enumerate(self.sampler.timesteps):
                pred = model(torch.cat([latents] * 2) if guided else latents, t, cond)
                if guided:
                    uncond, pred = pred.chunk(2)
                    pred = classifier_free_guidance(pred, uncond, guidance_scale)
                latents = self.sampler.step(pred, t, latents).prev_sample
                if callback_on_step_end is not None:
                    out = callback_on_step_end(self, "shape", i, t, {"latents": latents}) or {}
                    latents = out.get("latents", latents)
        if output_type == "latent":
            return TripoSGOutput(latents=latents) if return_dict else (None, latents, None)

        grids = self.decode_latents(latents, resolution, bounds)
        if output_type == "sdf":
            grids = [g.to("cpu") for g in grids]
            return TripoSGOutput(sdfs=grids) if return_dict else (None, None, grids)
        meshes = [extract_surface(g).to("cpu") for g in grids]
        if face_count is not None:
            meshes = [decimate(m, face_count) for m in meshes]
        for m in meshes:
            m.metadata = self.provenance(resolution=resolution)
        return TripoSGOutput(meshes=meshes) if return_dict else (meshes, None, None)
