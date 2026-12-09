"""TRELLIS, text to 3D: a prompt -> a mesh with vertex colours, in two flow-matching stages on voxels.

Port of ``TrellisTextTo3DPipeline`` from https://github.com/microsoft/TRELLIS (MIT). Stage 1 samples a 16^3
structure latent and decodes it to the occupied voxels of a 64^3 grid. Stage 2 samples the structured latent on
those voxels. The mesh decoder turns it into FlexiCubes features on a 256^3 grid (``output_type="raw"`` stops at
the mesh extracted from them); ``TrellisMeshProcessor.postprocess`` simplifies that mesh, unwraps it and bakes its
vertex colours into a texture.

The original also decodes the latent to 3D Gaussians and to a radiance field, and bakes the texture of its
exported mesh by rendering the Gaussians. Those decoders and that bake are not ported.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from ...schedulers import is_stock_euler
from ...sparse.tensor import SparseTensor
from ...utils import logging
from ...utils.mesh import Mesh
from ...utils.torch_utils import randn_tensor
from ..outputs import TextTo3DOutput
from ..pipeline_utils import TextTo3DPipeline, per_image, per_stage
from .mesh_processor import TrellisMeshProcessor

Latent = Union[torch.Tensor, SparseTensor]
logger = logging.get_logger(__name__)


@dataclass
class TrellisOutput(TextTo3DOutput):
    """
    Output of [`TrellisTextTo3DPipeline`].

    Args:
        meshes (`List[Mesh]`, *optional*):
            With `output_type="mesh"`: one finished [`Mesh`] per prompt, y up inside `[-1, 1]^3`, with a
            `material` holding the base colour unless texturing was skipped.
        latents (`List[SparseTensor]`, *optional*):
            With `output_type="latent"`: per prompt, the structured latent on the occupied voxels of the 64^3
            grid, as the mesh decoder takes it.
        raw_meshes (`List[Mesh]`, *optional*):
            With `output_type="raw"`: per prompt, the mesh extracted from the decoder's output, in the model's
            frame (z up, inside `[-0.5, 0.5]^3`), with a colour per vertex in `vertex_attrs["color"]`. It has a
            few hundred thousand triangles.
    """

    raw_meshes: Optional[List[Mesh]] = None


class TrellisTextTo3DPipeline(TextTo3DPipeline):
    """
    Pipeline for text-to-3D generation with TRELLIS. It generates a mesh with a base-colour texture.

    Two flow-matching stages run on voxels, both conditioned on CLIP text tokens: the structure stage finds the
    occupied voxels of a 64^3 grid, and the latent stage generates a structured latent on them. A decoder turns
    the latent into FlexiCubes features, from which a mesh with a colour per vertex is extracted. An export
    step then turns it into a finished mesh: the `postprocess` of the pipeline's `mesh_processor`, a
    [`TrellisMeshProcessor`].

    This pipeline inherits from [`TextTo3DPipeline`]. Check [`Pipeline`] for the methods shared by all pipelines
    (loading, saving, moving between devices).

    Args:
        tokenizer (`transformers.CLIPTokenizer`):
            The tokenizer of the text encoder.
        text_encoder (`transformers.CLIPTextModel`):
            The text encoder. The tokens of its last layer condition both flow transformers.
        structure_transformer ([`TrellisStructureFlowTransformer`]):
            The flow transformer of the structure stage, on a dense 16^3 grid.
        structure_decoder ([`Trellis2StructureDecoder`]):
            Decodes the structure latent to occupancy on a 64^3 grid. TRELLIS.2 uses the same decoder.
        latent_transformer ([`TrellisLatentFlowTransformer`]):
            The flow transformer of the latent stage, on the occupied voxels.
        mesh_decoder ([`TrellisMeshDecoder`]):
            Decodes the structured latent to FlexiCubes features on a 256^3 grid.
        scheduler ([`FlowMatchEulerScheduler`]):
            The scheduler used with both flow transformers.
    """

    output_types = ("mesh", "raw", "latent")
    stages = ("structure", "latent")

    def __init__(self, tokenizer, text_encoder, structure_transformer, structure_decoder, latent_transformer, mesh_decoder, scheduler):
        super().__init__()
        self.register_modules(tokenizer=tokenizer, text_encoder=text_encoder, structure_transformer=structure_transformer,
                              structure_decoder=structure_decoder, latent_transformer=latent_transformer, mesh_decoder=mesh_decoder,
                              scheduler=scheduler)
        # decoder's output to finished mesh; built here, not loaded, as diffusers builds its image processor
        self.mesh_processor = TrellisMeshProcessor()

    @torch.no_grad()
    def encode_prompt(self, prompt: Union[str, List[str]]) -> torch.Tensor:
        """
        Encode prompts into the tokens that condition the flow transformers.

        Args:
            prompt (`str` or `List[str]`):
                The prompt or prompts. Each is padded or cut to the 77 tokens of the text encoder.

        Returns:
            `torch.Tensor` of shape `(batch_size, 77, hidden_size)`: The tokens of the text encoder's last layer.
        """
        prompts = [prompt] if isinstance(prompt, str) else list(prompt)
        limit = self.tokenizer.model_max_length
        tokens = self.tokenizer(prompts, max_length=limit, padding="max_length", truncation=True, return_tensors="pt")
        untruncated = self.tokenizer(prompts, padding="longest", truncation=False, return_tensors="pt").input_ids
        if untruncated.shape[-1] > limit and not torch.equal(tokens.input_ids, untruncated):
            removed = self.tokenizer.batch_decode(untruncated[:, limit - 1:-1])  # the last kept position is the end token
            logger.warning(f"The following part of your input was truncated because the text encoder can only handle sequences "
                           f"up to {limit} tokens: {removed}")
        with self.on_device(self.text_encoder) as encoder:
            return encoder(input_ids=tokens.input_ids.to(self.device)).last_hidden_state

    def _sample(self, model, latents: Latent, cond: torch.Tensor, negative_cond: torch.Tensor, num_inference_steps: int,
                guidance_scale: float, guidance_interval: Sequence[float], shift: float, callback: Optional[Callable] = None,
                stage: str = "") -> Latent:
        """The sampling loop of both stages. ``latents`` is a tensor, or a SparseTensor whose features are stepped."""
        sparse = isinstance(latents, SparseTensor)
        device = latents.device
        self.scheduler.set_timesteps(num_inference_steps, device=device, shift=shift)
        cond, negative_cond = cond.to(device), negative_cond.to(device)
        # The same schedule in float64, as the original computes it. With the Euler scheduler the timestep and the
        # step size are also taken from it, which makes every step the original's; any other scheduler steps on
        # its own float32 schedule.
        sigmas = np.linspace(1, 0, num_inference_steps + 1)
        sigmas = (shift * sigmas / (1 + (shift - 1) * sigmas)).tolist()
        exact = is_stock_euler(self.scheduler)  # its shift is given per stage, so any configured shift goes
        strength = guidance_scale - 1  # the original's "cfg_strength"
        for i, t in enumerate(self.progress_bar(self.scheduler.timesteps, desc=stage)):
            if self.interrupt:  # set by a callback: stop sampling
                break
            sigma = sigmas[i]
            if exact:
                t = torch.tensor([self.scheduler.config["timestep_scale"] * sigma], device=device, dtype=torch.float32)[0]

            def run(c):
                out = model(latents, t, c, return_dict=False)[0]
                return out.feats if sparse else out

            pred = run(cond)
            if strength != 0 and guidance_interval[0] <= sigma <= guidance_interval[1]:
                pred = (1 + strength) * pred - strength * run(negative_cond)
            values = latents.feats if sparse else latents
            values = values - (sigma - sigmas[i + 1]) * pred if exact else self.scheduler.step(pred, t, values).prev_sample
            latents = latents.replace(values) if sparse else values
            if callback is not None:
                latents = (callback(self, stage, i, t, {"latents": latents}) or {}).get("latents", latents)
        return latents

    @torch.no_grad()
    def sample_structure(self, cond: torch.Tensor, negative_cond: torch.Tensor, num_inference_steps: int = 25,
                         guidance_scale: float = 8.5, guidance_interval: Sequence[float] = (0.5, 0.95), shift: float = 3.0,
                         generator: Optional[torch.Generator] = None, latents: Optional[torch.Tensor] = None,
                         callback_on_step_end: Optional[Callable] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Run the structure stage: sample the structure latent and decode it to occupied voxels.

        The sampling settings default to the original's.

        Args:
            cond (`torch.Tensor`):
                The tokens of one prompt, from [`~TrellisTextTo3DPipeline.encode_prompt`].
            negative_cond (`torch.Tensor`):
                The tokens of the negative prompt, of the same shape.
            num_inference_steps (`int`, *optional*, defaults to 25):
                The number of denoising steps.
            guidance_scale (`float`, *optional*, defaults to 8.5):
                The classifier-free guidance scale, where 1 means no guidance. It is the original's
                `cfg_strength` of 7.5 plus one.
            guidance_interval (`Sequence[float]`, *optional*, defaults to `(0.5, 0.95)`):
                The range of noise levels in which guidance is applied. Outside it the model is called once per step.
            shift (`float`, *optional*, defaults to 3.0):
                The timestep shift of the schedule. Above 1 it spends more steps at high noise.
            generator (`torch.Generator`, *optional*):
                The source of the starting noise.
            latents (`torch.Tensor`, *optional*):
                Starting noise of shape `(1, 8, 16, 16, 16)`, used in place of `generator`.
            callback_on_step_end (`Callable`, *optional*):
                Called after every step as `callback_on_step_end(pipe, "structure", step, timestep, {"latents": ...})`.

        Returns:
            `tuple`: The integer coordinates `(N, 3)` of the occupied voxels on the 64^3 grid, and the structure
            latent of shape `(1, 8, 16, 16, 16)`.
        """
        flow = self.structure_transformer
        r, device = flow.resolution, self.device
        if latents is None:
            latents = randn_tensor((1, flow.in_channels, r, r, r), generator, device, torch.float32)
        with self.on_device(flow) as model:
            latents = self._sample(model, latents.to(device, torch.float32), cond, negative_cond, num_inference_steps, guidance_scale,
                                   guidance_interval, shift, callback_on_step_end, stage="structure")
        with self.on_device(self.structure_decoder) as decoder:
            occupied = decoder(latents, return_dict=False)[0] > 0
        coords = torch.argwhere(occupied[0, 0]).int()
        logger.info(f"structure: {coords.shape[0]:,} occupied voxels on a {occupied.shape[-1]}^3 grid")
        return coords, latents

    @torch.no_grad()
    def sample_latent(self, cond: torch.Tensor, negative_cond: torch.Tensor, coords: torch.Tensor, num_inference_steps: int = 25,
                      guidance_scale: float = 8.5, guidance_interval: Sequence[float] = (0.5, 0.95), shift: float = 3.0,
                      generator: Optional[torch.Generator] = None, latents: Optional[torch.Tensor] = None,
                      callback_on_step_end: Optional[Callable] = None) -> SparseTensor:
        """
        Run the latent stage: sample the structured latent on the occupied voxels.

        The sampling settings default to the original's.

        Args:
            cond (`torch.Tensor`):
                The tokens of one prompt, from [`~TrellisTextTo3DPipeline.encode_prompt`].
            negative_cond (`torch.Tensor`):
                The tokens of the negative prompt, of the same shape.
            coords (`torch.Tensor`):
                The occupied voxels `(N, 3)` from [`~TrellisTextTo3DPipeline.sample_structure`].
            num_inference_steps (`int`, *optional*, defaults to 25):
                The number of denoising steps.
            guidance_scale (`float`, *optional*, defaults to 8.5):
                The classifier-free guidance scale, where 1 means no guidance.
            guidance_interval (`Sequence[float]`, *optional*, defaults to `(0.5, 0.95)`):
                The range of noise levels in which guidance is applied.
            shift (`float`, *optional*, defaults to 3.0):
                The timestep shift of the schedule.
            generator (`torch.Generator`, *optional*):
                The source of the starting noise.
            latents (`torch.Tensor`, *optional*):
                Starting noise of shape `(N, 8)`, one row per voxel of `coords`, used in place of `generator`.
            callback_on_step_end (`Callable`, *optional*):
                Called after every step as `callback_on_step_end(pipe, "latent", step, timestep, {"latents": ...})`,
                where the latents are a [`SparseTensor`].

        Returns:
            [`SparseTensor`]: The structured latent on the voxels of `coords`, as the mesh decoder takes it.
        """
        flow = self.latent_transformer
        device = self.device
        if coords.shape[0] == 0:
            raise ValueError("the structure stage found no occupied voxel; try another seed or prompt")
        if latents is None:
            latents = randn_tensor((coords.shape[0], flow.in_channels), generator, device, torch.float32)
        coords = torch.cat([torch.zeros_like(coords[:, :1]), coords], 1).to(device)
        noise = SparseTensor(coords, latents.to(device, torch.float32), flow.resolution, 1)
        with self.on_device(flow) as model:
            slat = self._sample(model, noise, cond, negative_cond, num_inference_steps, guidance_scale, guidance_interval, shift,
                                callback_on_step_end, stage="latent")
        return slat.replace(self.mesh_decoder.denormalize(slat.feats))

    @torch.no_grad()
    def decode_latents(self, slat: SparseTensor) -> Mesh:
        """
        Decode a structured latent to the raw mesh.

        Args:
            slat ([`SparseTensor`]):
                The structured latent from [`~TrellisTextTo3DPipeline.sample_latent`].

        Returns:
            [`Mesh`]: The mesh extracted from the decoder's FlexiCubes features, in the model's frame, on the CPU,
            with a colour per vertex in `vertex_attrs["color"]`.
        """
        with logging.log_step(logger, "decode") as note:
            with self.on_device(self.mesh_decoder) as decoder:
                decoded = decoder(slat.to(self.device), return_dict=False)[0]
            raw = self.mesh_processor.postprocess(decoded, output_type="raw")
            note["detail"] = f"raw mesh of {raw.num_faces:,} faces from {decoded.coords.shape[0]:,} voxels"
        return raw

    @torch.no_grad()
    def __call__(
        self,
        prompt: Union[str, List[str]],
        *,
        negative_prompt: str = "",
        num_inference_steps=None,
        guidance_scale=None,
        generator=None,
        latents=None,
        texture: bool = True,
        texture_size: int = 1024,
        output_type: str = "mesh",
        face_count: Optional[int] = None,
        return_dict: bool = True,
        callback_on_step_end: Optional[Callable] = None,
    ):
        """
        Generate a textured mesh from a prompt.

        Args:
            prompt (`str` or `List[str]`):
                The prompt or prompts describing the objects to generate. A list is generated one prompt after
                another.
            negative_prompt (`str`, *optional*, defaults to `""`):
                What guidance steers away from. The original uses the empty prompt.
            num_inference_steps (`int` or `Dict[str, int]`, *optional*):
                The number of denoising steps of both samplings, or a dict naming stages among `"structure"` and
                `"latent"`. Stages that are not named keep the original's 25.
            guidance_scale (`float` or `Dict[str, float]`, *optional*):
                The classifier-free guidance scale of both samplings, or a dict naming stages. 1 means no
                guidance. Stages that are not named keep 8.5, the original's `cfg_strength` of 7.5 plus one.
            generator (`torch.Generator` or `List[torch.Generator]`, *optional*):
                The source of the starting noise of both samplings. A list gives one generator per prompt.
            latents (`torch.Tensor` or `Dict[str, torch.Tensor]`, *optional*):
                Starting noise in place of `generator`, as a dict naming stages; a single tensor is the structure
                stage's, of shape `(1, 8, 16, 16, 16)`. The latent stage's has one row of 8 values per occupied
                voxel. Only with a single prompt.
            texture (`bool`, *optional*, defaults to `True`):
                Whether to unwrap the mesh and bake its vertex colours into a texture. Without it the mesh has
                no material.
            texture_size (`int`, *optional*, defaults to 1024):
                The side of the baked texture in pixels.
            output_type (`str`, *optional*, defaults to `"mesh"`):
                `"mesh"` returns finished meshes, `"raw"` the meshes extracted from the decoder's output, and
                `"latent"` the structured latents with nothing decoded.
            face_count (`int`, *optional*):
                The number of triangles of a finished mesh. `None` means 5% of the raw mesh's, as the original's
                export keeps.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return a [`~pipelines.trellis.pipeline_trellis_text_to_3d.TrellisOutput`] or a tuple.
            callback_on_step_end (`Callable`, *optional*):
                A function called after every step of both samplings as
                `callback_on_step_end(pipe, stage, step, timestep, callback_kwargs)`, where `stage` is the name of
                the sampling, `step` its step index (restarting at 0 for each sampling) and `callback_kwargs` a dict
                with the current `latents`. It may return a dict with `latents` to replace them.

        Returns:
            [`~pipelines.trellis.pipeline_trellis_text_to_3d.TrellisOutput`] or `tuple`:
            With `return_dict=True`, an output whose fields are filled according to `output_type`. Otherwise the
            tuple of its fields, `meshes` first.

        Examples:

        ```py
        >>> import torch
        >>> import sculptors as sc

        >>> pipe = sc.Pipeline.from_pretrained("sculptors-community/TRELLIS-text-xlarge").to("cuda")
        >>> mesh = pipe(prompt="a chair looking like an avocado", generator=torch.Generator("cpu").manual_seed(1)).meshes[0]
        >>> sc.export_to_glb(mesh, "chair.glb")
        ```
        """
        self._interrupt = False
        if output_type not in self.output_types:
            raise ValueError(f"unknown output_type {output_type!r}")
        steps = per_stage(num_inference_steps, self.stages, "num_inference_steps")
        guidance = per_stage(guidance_scale, self.stages, "guidance_scale")
        noise = per_stage(latents if latents is None or isinstance(latents, dict) else {"structure": latents}, self.stages, "latents")
        callback = {} if callback_on_step_end is None else {"callback_on_step_end": callback_on_step_end}

        def of(stage: str) -> dict:  # a stage whose setting was not given keeps the original's default
            names = {"num_inference_steps": steps, "guidance_scale": guidance, "latents": noise}
            return {**{name: values[stage] for name, values in names.items() if stage in values}, **callback}

        prompts = [prompt] if isinstance(prompt, str) else list(prompt)
        if latents is not None and len(prompts) != 1:
            raise ValueError("latents are the noise of one shape: pass a single prompt with them")
        negative_cond = self.encode_prompt(negative_prompt)
        out = TrellisOutput(raw_meshes=[], latents=[])
        for text, generator in zip(prompts, per_image(generator, len(prompts))):
            cond = self.encode_prompt(text)
            coords, _ = self.sample_structure(cond, negative_cond, generator=generator, **of("structure"))
            slat = self.sample_latent(cond, negative_cond, coords, generator=generator, **of("latent"))
            if output_type == "latent":
                out.latents.append(slat)
            else:
                out.raw_meshes.append(self.decode_latents(slat))
        if output_type == "latent":
            out = TrellisOutput(latents=out.latents)
        elif output_type == "mesh":  # "raw" keeps what the decoder gave; the mesh processor finishes it
            out = TrellisOutput(meshes=[
                self.mesh_processor.postprocess(raw, output_type=output_type, face_count=face_count, texture=texture,
                                                texture_size=texture_size, device=self.device,
                                                metadata=self.provenance(prompt=text))
                for raw, text in zip(out.raw_meshes, prompts)])
        else:
            out.latents = None
        return out if return_dict else out.to_tuple()
