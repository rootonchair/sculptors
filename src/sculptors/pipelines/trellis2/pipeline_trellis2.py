"""TRELLIS.2: one image -> a textured mesh, in three flow-matching stages on voxels.

Port of https://github.com/microsoft/TRELLIS.2 (MIT). Stage 1 samples a 16^3 structure
latent and decodes it to the occupied voxels; stage 2 samples a shape latent on those
voxels and decodes it to a mesh; stage 3 samples a texture latent and decodes it to
PBR attributes on the surface voxels.

The three stages are checked against the original (see the README). The decoders give a raw mesh plus
PBR attributes on voxels (``output_type="raw"``); ``Trellis2Output.postprocess`` rebuilds, simplifies, unwraps
and bakes them into the finished textured mesh the call returns by default.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from ...utils.mesh import Material, Mesh
from ...geom.dual_grid import flexible_dual_grid_to_mesh
from ...geom.sdf import closest_point_on_mesh, watertight
from ...geom.simplify import cluster_decimate, decimate
from ...geom.topology import fill_holes, remove_small_components
from ...geom.uv import uv_unwrap
from ...raster.bake import bake_voxels
from ..outputs import ImageTo3DOutput
from ..pipeline_utils import ImageTo3DPipeline, per_image, per_stage
from ...schedulers import FlowMatchEulerScheduler
from ...sparse.tensor import SparseTensor
from ...utils.torch_utils import randn_tensor
from ..image_conditioning import ImageConditionMixin

SIGMA_MIN = 1e-5  # of the original's flow: x_t = (1 - t) x_0 + (sigma_min + (1 - sigma_min) t) noise


def _spread(x: torch.Tensor, sparse: bool) -> torch.Tensor:
    """Standard deviation of each sample of ``x`` (B, L, C), reduced in the order the original uses so that the
    result is the same to the last bit: over a channels-first copy for a dense latent, and as
    ``sqrt(mean(x^2) - mean(x)^2)`` with tokens averaged after channels for a latent on voxels."""
    if not sparse:
        return x.transpose(1, 2).contiguous().std((1, 2), keepdim=True)
    lengths = torch.tensor([x.shape[1]], device=x.device)

    def mean(v):
        return torch.stack([torch.segment_reduce(row.mean(1, keepdim=True), "mean", lengths=lengths) for row in v])

    return (mean(x ** 2) - mean(x) ** 2).sqrt()


def guided_velocity(model: Callable, sample: torch.Tensor, sigma: float, cond: Union[torch.Tensor, Tuple[torch.Tensor, ...]],
                    guidance_scale: float, guidance_rescale: float = 0.0, guidance_interval: Sequence[float] = (0.0, 1.0),
                    sparse: bool = False) -> torch.Tensor:
    """The original's guidance: classifier-free guidance only while ``sigma`` is inside ``guidance_interval``,
    against an all-zero image embedding, with the predicted clean sample rescaled to the spread of the
    conditional one (``guidance_rescale``). ``model(context) -> velocity`` for the current sample (B, L, C).
    ``cond`` may be a tuple of tensors (Pixal3D: global tokens and projected features); all are zeroed.
    ``sparse``: the latent lives on voxels (the original measures its spread differently, see ``_spread``).
    The operations are in the original's order: half-precision models amplify a last-bit difference to 1%."""
    if guidance_scale == 1 or not guidance_interval[0] <= sigma <= guidance_interval[1]:
        return model(cond)
    zero = torch.zeros_like(cond) if torch.is_tensor(cond) else tuple(torch.zeros_like(c) for c in cond)
    pos, neg = model(cond), model(zero)
    pred = guidance_scale * pos + (1 - guidance_scale) * neg
    if guidance_rescale > 0:
        noise_level = SIGMA_MIN + (1 - SIGMA_MIN) * sigma

        def clean(v):
            return (1 - SIGMA_MIN) * sample - noise_level * v

        x0_pos, x0 = clean(pos), clean(pred)
        rescaled = x0 * (_spread(x0_pos, sparse) / _spread(x0, sparse))
        x0 = guidance_rescale * rescaled + (1 - guidance_rescale) * x0
        pred = ((1 - SIGMA_MIN) * sample - x0) / noise_level
    return pred


PBR_LAYOUT = {"base_color": slice(0, 3), "metallic": slice(3, 4), "roughness": slice(4, 5), "alpha": slice(5, 6)}
VOXEL_MARGIN = 0.5  # how far outside its voxel a dual vertex may sit, in voxels


@dataclass
class Trellis2Output(ImageTo3DOutput):
    """
    Output of [`Trellis2Pipeline`] and [`Pixal3DPipeline`].

    Args:
        meshes (`List[Mesh]`, *optional*):
            With `output_type="mesh"`: one finished [`Mesh`] per image, y up inside `[-1, 1]^3`, with a
            `material` unless the texture stage was skipped.
        latents (`List[Dict[str, SparseTensor]]`, *optional*):
            With `output_type="latent"`: per image, a dict with the `"shape"` latent and the `"texture"` latent
            (`None` without the texture stage), as the decoders take them.
        raw_meshes (`List[Mesh]`, *optional*):
            With `output_type="raw"`: per image, the mesh the shape decoder gives, in the model's frame (inside
            `[-0.5, 0.5]^3`). It has millions of triangles, and open and non-manifold edges.
        voxel_coords (`List[torch.Tensor]`, *optional*):
            With `output_type="raw"`: per image, the integer coordinates `(N, 3)` of the surface voxels on a
            `resolutions[i]^3` grid over the same cube. Empty without the texture stage.
        voxel_attrs (`List[torch.Tensor]`, *optional*):
            With `output_type="raw"`: per image, the PBR attributes `(N, 6)` of those voxels in `[0, 1]`: base
            colour (3 channels), metallic, roughness and alpha.
        resolutions (`List[int]`, *optional*):
            With `output_type="raw"`: per image, the resolution the shape was decoded at: 512, 1024 or up to
            1536.
    """

    raw_meshes: Optional[List[Mesh]] = None
    voxel_coords: Optional[List[torch.Tensor]] = None
    voxel_attrs: Optional[List[torch.Tensor]] = None
    resolutions: Optional[List[int]] = None

    def postprocess(self, index: int = 0, face_count: int = 200_000, texture_size: int = 2048, remesh: Optional[int] = 512,
                    project: float = 0.5, uv_method: Optional[str] = None, common_frame: bool = True, device=None) -> Mesh:
        """
        Turn the raw output of one image into a finished, textured mesh. The pipeline calls this for every image
        with `output_type="mesh"`; with `output_type="raw"` you call it yourself, as many times as needed.

        The steps are:

        1. Rebuild the raw mesh as a closed surface on a `remesh^3` grid. The raw mesh has open and non-manifold
           edges that no edge collapse gets through. Thin sheets come out as thin solids, about one grid cell
           thicker.
        2. Simplify to `face_count` triangles and drop small floating pieces.
        3. Move the vertices the fraction `project` of the way back to the raw surface, which undoes most of the
           thickening and keeps nearby sheets from taking each other's colour.
        4. Unwrap UVs.
        5. Bake base colour, metallic and roughness from the voxels into textures, reading each texel at the
           closest point of the raw mesh, as the original does.

        Args:
            index (`int`, *optional*, defaults to 0):
                Which image's result to process.
            face_count (`int`, *optional*, defaults to 200000):
                The number of triangles of the result.
            texture_size (`int`, *optional*, defaults to 2048):
                The side of the baked textures in pixels.
            remesh (`int`, *optional*, defaults to 512):
                The grid resolution of the rebuild. `None` skips it; simplification then cannot get through the
                open edges and falls back to vertex clustering, which breaks thin parts up.
            project (`float`, *optional*, defaults to 0.5):
                The fraction of the way the vertices move back to the raw surface. 0 leaves them where
                simplification put them.
            uv_method (`str`, *optional*):
                The method of `sculptors.geom.uv_unwrap`. By default xatlas below 50,000 faces when it is
                installed, and a box projection above.
            common_frame (`bool`, *optional*, defaults to `True`):
                Put the result in the frame of every finished mesh: turned y up as the original's export does, and
                scaled by two into `[-1, 1]^3`. `False` keeps the model's frame.
            device (`str` or `torch.device`, *optional*):
                Where the mesh work and the baking run. Defaults to the device of the raw mesh, the CPU. A CUDA
                device is several times faster.

        Returns:
            [`Mesh`]: The finished mesh on the CPU, with UVs and a `material`. Without a texture stage it has
            neither.

        Examples:

        ```py
        >>> out = pipe(image=image, generator=generator, output_type="raw")
        >>> preview = out.postprocess(face_count=20_000, texture_size=1024, device="cuda")
        >>> final = out.postprocess(face_count=200_000, texture_size=4096, device="cuda")
        ```
        """
        raw = mesh = self.raw_meshes[index].to(device) if device is not None else self.raw_meshes[index]
        if remesh:
            # the rebuild samples every triangle; beyond a few triangles per grid cell they add nothing
            mesh = watertight(cluster_decimate(mesh, 3_000_000), remesh).to(mesh.device)
        mesh = remove_small_components(decimate(mesh, face_count))
        nearest: dict = {}  # the raw mesh's vertex tree, shared by the two uses below
        if remesh and project:
            # Rebuilding and simplifying leave the surface a few voxels off the raw one. Where two sheets lie that
            # close, a patch can end up nearer the wrong one and take its colour; pulling the vertices back avoids it.
            v = mesh.vertices
            mesh = Mesh(v + project * (closest_point_on_mesh(raw, v, cache=nearest) - v), mesh.faces)
        if not remesh:
            mesh = fill_holes(mesh, max_edges=64)
        material = None
        if self.voxel_attrs:
            mesh = uv_unwrap(mesh, uv_method)
            tex, _ = bake_voxels(mesh, self.voxel_coords[index], self.voxel_attrs[index], self.resolutions[index], texture_size,
                                 reference=raw, reference_cache=nearest)
            tex = tex.clamp(0, 1).cpu()
            material = Material(**{k: tex[..., PBR_LAYOUT[k]] for k in ("base_color", "metallic", "roughness")})
        vertices = 2.0 * self._to_gltf_frame(mesh.vertices) if common_frame else mesh.vertices
        return Mesh(vertices, mesh.faces, uvs=mesh.uvs, material=material,
                    metadata={"pipeline": self._pipeline_name, "resolution": self.resolutions[index]}).to("cpu")

    _pipeline_name = "Trellis2Pipeline"

    @staticmethod
    def _to_gltf_frame(v: torch.Tensor) -> torch.Tensor:
        return torch.stack([v[:, 0], v[:, 2], -v[:, 1]], 1)


class Trellis2Pipeline(ImageConditionMixin, ImageTo3DPipeline):
    """
    Pipeline for image-to-3D generation with TRELLIS.2. It generates a mesh with PBR textures.

    Three flow-matching stages run on voxels: the structure stage finds the occupied voxels of a coarse grid,
    the shape stage generates a latent on them that is decoded to a mesh, and the texture stage generates a
    latent on the same voxels that is decoded to PBR attributes. An export step then turns the decoders' output
    into a finished mesh; see [`~pipelines.trellis2.pipeline_trellis2.Trellis2Output.postprocess`].

    This pipeline inherits from [`ImageTo3DPipeline`]. Check [`Pipeline`] for the methods shared by all pipelines
    (loading, saving, moving between devices).

    Args:
        processor ([`Trellis2ImageProcessor`]):
            Crops the image to the object, puts it on black and normalises it for the image encoder.
        image_encoder (`transformers.DINOv3ViTModel`):
            The image encoder. The image is encoded at 512 pixels and, for all types but `"512"`, at 1024.
        structure_flow ([`Trellis2FlowTransformer`]):
            The flow transformer of the structure stage, on a dense 16^3 grid.
        structure_decoder ([`Trellis2StructureDecoder`]):
            Decodes the structure latent to occupancy on a 64^3 grid.
        scheduler ([`FlowMatchEulerScheduler`]):
            The scheduler used with every flow transformer.
        shape_flow_512 ([`Trellis2FlowTransformer`], *optional*):
            The flow transformer of the shape stage at 512.
        shape_flow_1024 ([`Trellis2FlowTransformer`], *optional*):
            The flow transformer of the shape stage at 1024 and above.
        shape_decoder ([`Trellis2SparseDecoder`], *optional*):
            Decodes the shape latent to a flexible dual grid, which becomes the raw mesh.
        texture_flow_512 ([`Trellis2FlowTransformer`], *optional*):
            The flow transformer of the texture stage at 512.
        texture_flow_1024 ([`Trellis2FlowTransformer`], *optional*):
            The flow transformer of the texture stage at 1024 and above.
        texture_decoder ([`Trellis2SparseDecoder`], *optional*):
            Decodes the texture latent to PBR attributes on the surface voxels.
        background_remover ([`BackgroundRemoverMixin`], *optional*):
            Gives images without an alpha channel their object mask, for example [`BiRefNet`].

    A pipeline that holds only some of the optional components can run the stages it has through the stage
    methods.
    """

    component_names = ("processor", "image_encoder", "structure_flow", "structure_decoder", "shape_flow_512", "shape_flow_1024",
                       "shape_decoder", "texture_flow_512", "texture_flow_1024", "texture_decoder", "scheduler", "background_remover")
    optional_components = ("shape_flow_512", "shape_flow_1024", "shape_decoder", "texture_flow_512", "texture_flow_1024",
                           "texture_decoder", "background_remover")
    output_types = ("mesh", "raw", "latent")
    stages = ("structure", "shape", "shape_hr", "texture")  # shape_hr: the second sampling of the cascade types

    def __init__(self, processor, image_encoder, structure_flow, structure_decoder, scheduler, shape_flow_512=None,
                 shape_flow_1024=None, shape_decoder=None, texture_flow_512=None, texture_flow_1024=None, texture_decoder=None,
                 background_remover=None):
        self.register_components(
            processor=processor, image_encoder=image_encoder, structure_flow=structure_flow, structure_decoder=structure_decoder,
            shape_flow_512=shape_flow_512, shape_flow_1024=shape_flow_1024, shape_decoder=shape_decoder,
            texture_flow_512=texture_flow_512, texture_flow_1024=texture_flow_1024, texture_decoder=texture_decoder,
            scheduler=scheduler, background_remover=background_remover)

    @torch.no_grad()
    def encode_image(self, image, size: int = 512, masks: Optional[list] = None) -> torch.Tensor:
        """
        Encode images into the tokens that condition the flow transformers.

        As in the original, these are the tokens of the encoder's last layer before its own final norm, normalised
        without a learned scale: the class token, the register tokens and the patches.

        Args:
            image (`PIL.Image.Image`, `np.ndarray`, `torch.Tensor` or a `list` of them):
                The image or images.
            size (`int`, *optional*, defaults to 512):
                The side the image is resized to. The 512 models are conditioned at 512 and the 1024 models at 1024.
            masks (`list`, *optional*):
                Foreground masks already computed with `remove_background`, one per image, so that the background
                remover runs once for both sizes. An entry of `None` uses the image's own alpha channel.

        Returns:
            `torch.Tensor`: The conditioning tokens, of shape `(batch_size, 5 + (size / 16)^2, 1024)`.
        """
        images = self.processor.as_list(image)
        inputs = self.processor(images=images, masks=self.remove_background(images) if masks is None else masks, size=size)
        with self.on_device(self.image_encoder) as enc:
            hidden = enc(inputs.pixel_values.to(self.device, enc.dtype), output_hidden_states=True).hidden_states[-1]
        return F.layer_norm(hidden.float(), hidden.shape[-1:]).to(hidden.dtype)

    def _sample(self, model, latents: torch.Tensor, cond, coords: torch.Tensor, num_inference_steps: int,
                guidance_scale: float, guidance_rescale: float, guidance_interval: Sequence[float], shift: float,
                callback: Optional[Callable] = None, sparse: bool = False, stage: str = "") -> torch.Tensor:
        self.scheduler.set_timesteps(num_inference_steps, device=latents.device, shift=shift)
        cond = cond.to(latents.device) if torch.is_tensor(cond) else tuple(c.to(latents.device) for c in cond)

        def run(c):  # a tuple is (image tokens, features projected onto the voxels)
            out = model(latents, t, c, coords, return_dict=False) if torch.is_tensor(c) else model(latents, t, c[0], coords, c[1], return_dict=False)
            return out[0].to(latents.dtype)

        # The same schedule in float64, as the original computes it. One of its values lands exactly on the edge
        # of the guidance interval (0.6 with shift 3), so float32 rounding would decide whether that step is guided.
        # With the Euler scheduler the timestep and the step size are also taken from it, which makes every step
        # equal to the original's to the last bit; any other scheduler steps on its own float32 schedule.
        sigmas = np.linspace(1, 0, num_inference_steps + 1)
        sigmas = (shift * sigmas / (1 + (shift - 1) * sigmas)).tolist()
        exact = type(self.scheduler) is FlowMatchEulerScheduler and len(self.scheduler.timesteps) == num_inference_steps
        for i, t in enumerate(self.scheduler.timesteps):
            sigma = sigmas[i]
            if exact:
                t = torch.tensor([self.scheduler.config["timestep_scale"] * sigma], device=latents.device, dtype=torch.float32)[0]
            pred = guided_velocity(run, latents, sigma, cond, guidance_scale, guidance_rescale, guidance_interval, sparse)
            if exact:
                latents = latents - (sigma - sigmas[i + 1]) * pred
            else:
                latents = self.scheduler.step(pred, t, latents).prev_sample
            if callback is not None:
                latents = (callback(self, stage, i, t, {"latents": latents}) or {}).get("latents", latents)
        return latents

    @torch.no_grad()
    def sample_structure(self, cond: torch.Tensor, resolution: int = 32, num_inference_steps: int = 12, guidance_scale: float = 7.5,
                         guidance_rescale: float = 0.7, guidance_interval: Sequence[float] = (0.6, 1.0), shift: float = 5.0,
                         generator: Optional[torch.Generator] = None, latents: Optional[torch.Tensor] = None,
                         callback_on_step_end: Optional[Callable] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Run the structure stage: sample the structure latent and decode it to occupied voxels.

        The sampling settings default to the original's.

        Args:
            cond (`torch.Tensor`):
                The conditioning tokens of one image, from [`~Trellis2Pipeline.encode_image`].
            resolution (`int`, *optional*, defaults to 32):
                The grid the occupied voxels are returned on: 32 for the 512 shape model, 64 for the 1024 model
                used without a cascade. The decoder's 64^3 occupancy is pooled down to it.
            num_inference_steps (`int`, *optional*, defaults to 12):
                The number of denoising steps.
            guidance_scale (`float`, *optional*, defaults to 7.5):
                The classifier-free guidance scale.
            guidance_rescale (`float`, *optional*, defaults to 0.7):
                How far the guided prediction is rescaled to the spread of the conditional one, between 0 and 1.
            guidance_interval (`Sequence[float]`, *optional*, defaults to `(0.6, 1.0)`):
                The range of noise levels in which guidance is applied. Outside it the model is called once per step.
            shift (`float`, *optional*, defaults to 5.0):
                The timestep shift of the schedule. Above 1 it spends more steps at high noise.
            generator (`torch.Generator`, *optional*):
                The source of the starting noise.
            latents (`torch.Tensor`, *optional*):
                Starting noise of shape `(1, 8, 16, 16, 16)`, used in place of `generator`.
            callback_on_step_end (`Callable`, *optional*):
                Called after every step as `callback_on_step_end(pipe, "structure", step, timestep, {"latents": ...})`.

        Returns:
            `tuple`: The integer coordinates `(N, 3)` of the occupied voxels on a `resolution^3` grid, and the
            structure latent of shape `(1, 8, 16, 16, 16)`.
        """
        flow = self.structure_flow
        r, device = flow.resolution, self.device
        if latents is None:
            latents = randn_tensor((1, flow.in_channels, r, r, r), generator, device, torch.float32)
        tokens = latents.to(device, torch.float32).flatten(2).transpose(1, 2)
        g = torch.arange(r)  # on the CPU: the original builds this model's rotary phases there
        coords = torch.stack(torch.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
        with self.on_device(flow) as model:
            tokens = self._sample(model, tokens, cond, coords, num_inference_steps, guidance_scale, guidance_rescale,
                                  guidance_interval, shift, callback_on_step_end, stage="structure")
        latents = tokens.transpose(1, 2).reshape(1, flow.in_channels, r, r, r)
        with self.on_device(self.structure_decoder) as decoder:
            occupied = decoder(latents, return_dict=False)[0] > 0
        ratio = occupied.shape[-1] // resolution
        if ratio > 1:  # a coarse voxel is occupied when any of its fine voxels is
            occupied = F.max_pool3d(occupied.float(), ratio, ratio) > 0.5
        return occupied[0, 0].nonzero().int(), latents

    # -- stage 2: shape -------------------------------------------------------
    def _sample_latent(self, flow, coords: torch.Tensor, cond, channels: int, concat: Optional[torch.Tensor],
                       generator, latents, callback, stage: str = "", **sampling) -> torch.Tensor:
        """Normalised latent (N, channels) on the voxels ``coords`` (N, 3); ``concat`` (N, C) is appended to every model input."""
        if latents is None:
            latents = randn_tensor((coords.shape[0], channels), generator, self.device, torch.float32)
        tokens = latents.to(self.device, torch.float32)[None]
        coords = coords.to(self.device)
        with self.on_device(flow) as model:
            def call(x, t, c, xyz, *projected, return_dict=True):
                return model(x if concat is None else torch.cat([x, concat[None].to(x)], -1), t, c, xyz, *projected, return_dict=return_dict)

            tokens = self._sample(call, tokens, cond, coords, callback=callback, sparse=True, stage=stage, **sampling)
        return tokens[0]

    @staticmethod
    def _coarsen(fine: torch.Tensor, lr_resolution: int, resolution: int) -> torch.Tensor:
        """Voxels of the ``lr_resolution`` grid -> the latent voxels of a ``resolution`` shape that contain them."""
        return torch.unique(((fine + 0.5) / lr_resolution * (resolution // 16)).int(), dim=0)

    @torch.no_grad()
    def sample_shape(self, cond, coords: torch.Tensor, cond_hr=None, resolution: int = 1024,
                     max_num_tokens: int = 49152, num_inference_steps: int = 12, guidance_scale: float = 7.5,
                     guidance_rescale: float = 0.5, guidance_interval: Sequence[float] = (0.6, 1.0), shift: float = 3.0,
                     generator: Optional[torch.Generator] = None, latents: Optional[torch.Tensor] = None,
                     latents_hr: Optional[torch.Tensor] = None, callback_on_step_end: Optional[Callable] = None,
                     flow=None, num_inference_steps_hr: Optional[int] = None,
                     guidance_scale_hr: Optional[float] = None) -> Tuple[SparseTensor, int]:
        """
        Run the shape stage: sample the shape latent on the occupied voxels.

        Without `cond_hr` the latent is sampled once on `coords`. With `cond_hr` it is a cascade: the 512 latent is
        upsampled through the decoder to find the surface more finely, and the 1024 model samples again on those
        voxels.

        The sampling settings default to the original's.

        Args:
            cond (`torch.Tensor` or `tuple`):
                The conditioning of the first sampling: the tokens of the image at 512, or at 1024 when `flow` is
                the 1024 model.
            coords (`torch.Tensor`):
                The occupied voxels `(N, 3)` from [`~Trellis2Pipeline.sample_structure`].
            cond_hr (`torch.Tensor`, `tuple` or `Callable`, *optional*):
                The conditioning of the cascade's second sampling: the tokens of the image at 1024. It may be a
                function `(voxels, resolution) -> conditioning` for a conditioning that depends on the voxels, as in
                Pixal3D.
            resolution (`int`, *optional*, defaults to 1024):
                The target resolution of the cascade: 1024 or 1536.
            max_num_tokens (`int`, *optional*, defaults to 49152):
                The token limit of the second sampling. When the voxels exceed it, the resolution drops in steps of
                128, down to 1024 at least.
            num_inference_steps (`int`, *optional*, defaults to 12):
                The number of denoising steps of the first sampling.
            guidance_scale (`float`, *optional*, defaults to 7.5):
                The classifier-free guidance scale of the first sampling.
            guidance_rescale (`float`, *optional*, defaults to 0.5):
                How far the guided prediction is rescaled to the spread of the conditional one.
            guidance_interval (`Sequence[float]`, *optional*, defaults to `(0.6, 1.0)`):
                The range of noise levels in which guidance is applied.
            shift (`float`, *optional*, defaults to 3.0):
                The timestep shift of the schedule.
            generator (`torch.Generator`, *optional*):
                The source of the starting noise of both samplings.
            latents (`torch.Tensor`, *optional*):
                Starting noise `(N, 32)` of the first sampling.
            latents_hr (`torch.Tensor`, *optional*):
                Starting noise of the cascade's second sampling, one row per voxel it runs on.
            callback_on_step_end (`Callable`, *optional*):
                Called after every step as `callback_on_step_end(pipe, stage, step, timestep, {"latents": ...})`,
                with the stage `"shape"`, then `"shape_hr"` for the cascade's second sampling.
            flow ([`Trellis2FlowTransformer`], *optional*):
                The model of a single sampling. Defaults to `shape_flow_512`; pass `shape_flow_1024` with `coords`
                on a 64^3 grid for the `"1024"` type. Ignored with `cond_hr`.
            num_inference_steps_hr (`int`, *optional*):
                The number of steps of the cascade's second sampling. Defaults to `num_inference_steps`.
            guidance_scale_hr (`float`, *optional*):
                The guidance scale of the cascade's second sampling. Defaults to `guidance_scale`.

        Returns:
            `tuple`: The shape latent as a [`SparseTensor`] on a `resolution // 16` grid, and the resolution it
            decodes at.
        """
        sampling = dict(num_inference_steps=num_inference_steps, guidance_scale=guidance_scale, guidance_rescale=guidance_rescale,
                        guidance_interval=guidance_interval, shift=shift)
        decoder = self.shape_decoder
        flow = self.shape_flow_512 if flow is None or cond_hr is not None else flow
        channels = flow.in_channels
        low = self._sample_latent(flow, coords, cond, channels, None, generator, latents, callback_on_step_end, "shape", **sampling)
        lr_resolution = flow.resolution * 16
        batch = torch.zeros(coords.shape[0], 1, dtype=torch.int32, device=self.device)
        slat = SparseTensor(torch.cat([batch, coords.to(self.device).int()], 1), decoder.denormalize(low), lr_resolution // 16)
        if cond_hr is None:
            return slat, lr_resolution
        with self.on_device(decoder) as dec:
            fine = dec.upsample(slat.replace(slat.feats.to(dec.dtype)), 4)[:, 1:]  # on the lr_resolution grid
        while True:
            hr_coords = self._coarsen(fine, lr_resolution, resolution)
            if hr_coords.shape[0] < max_num_tokens or resolution == 1024:
                break
            resolution -= 128
        if callable(cond_hr):
            cond_hr = cond_hr(hr_coords, resolution)
        if num_inference_steps_hr is not None:
            sampling["num_inference_steps"] = num_inference_steps_hr
        if guidance_scale_hr is not None:
            sampling["guidance_scale"] = guidance_scale_hr
        high = self._sample_latent(self.shape_flow_1024, hr_coords, cond_hr, channels, None, generator, latents_hr,
                                   callback_on_step_end, "shape_hr", **sampling)
        batch = torch.zeros(hr_coords.shape[0], 1, dtype=torch.int32, device=self.device)
        return SparseTensor(torch.cat([batch, hr_coords.int()], 1), decoder.denormalize(high), resolution // 16), resolution

    @torch.no_grad()
    def decode_shape(self, slat: SparseTensor, resolution: int) -> Tuple[Mesh, List[torch.Tensor], SparseTensor]:
        """
        Decode a shape latent to the raw mesh.

        Args:
            slat ([`SparseTensor`]):
                The shape latent from [`~Trellis2Pipeline.sample_shape`].
            resolution (`int`):
                The resolution the latent decodes at, as returned with it.

        Returns:
            `tuple`: The raw [`Mesh`] in `[-0.5, 0.5]^3`; the subdivisions the decoder predicted, which the texture
            decoder follows; and the decoder's raw output as a [`SparseTensor`].
        """
        with self.on_device(self.shape_decoder) as dec:
            raw, subs = dec(slat.replace(slat.feats.to(dec.dtype)), return_dict=False)
        h = raw.feats.float()
        vertices, faces = flexible_dual_grid_to_mesh(
            raw.coords[:, 1:], (1 + 2 * VOXEL_MARGIN) * torch.sigmoid(h[:, 0:3]) - VOXEL_MARGIN, h[:, 3:6] > 0,
            F.softplus(h[:, 6:7]), grid_size=resolution)
        return Mesh(vertices.cpu(), faces.cpu()), subs, raw

    # -- stage 3: texture -----------------------------------------------------
    @torch.no_grad()
    def sample_texture(self, cond: torch.Tensor, shape_slat: SparseTensor, flow=None, num_inference_steps: int = 12,
                       guidance_scale: float = 1.0, guidance_rescale: float = 0.0, guidance_interval: Sequence[float] = (0.6, 0.9),
                       shift: float = 3.0, generator: Optional[torch.Generator] = None, latents: Optional[torch.Tensor] = None,
                       callback_on_step_end: Optional[Callable] = None) -> SparseTensor:
        """
        Run the texture stage: sample the texture latent on the voxels of the shape latent, conditioned on it.

        Args:
            cond (`torch.Tensor` or `tuple`):
                The conditioning tokens of the image, at the size the model was trained with.
            shape_slat ([`SparseTensor`]):
                The shape latent from [`~Trellis2Pipeline.sample_shape`].
            flow ([`Trellis2FlowTransformer`], *optional*):
                The texture model. Defaults to `texture_flow_1024`; pass `texture_flow_512` for a 512 shape.
            num_inference_steps (`int`, *optional*, defaults to 12):
                The number of denoising steps.
            guidance_scale (`float`, *optional*, defaults to 1.0):
                The classifier-free guidance scale. The original samples the texture without guidance.
            guidance_rescale (`float`, *optional*, defaults to 0.0):
                How far the guided prediction is rescaled to the spread of the conditional one.
            guidance_interval (`Sequence[float]`, *optional*, defaults to `(0.6, 0.9)`):
                The range of noise levels in which guidance is applied, when it is on.
            shift (`float`, *optional*, defaults to 3.0):
                The timestep shift of the schedule.
            generator (`torch.Generator`, *optional*):
                The source of the starting noise.
            latents (`torch.Tensor`, *optional*):
                Starting noise `(N, 32)`, one row per voxel of `shape_slat`.
            callback_on_step_end (`Callable`, *optional*):
                Called after every step as `callback_on_step_end(pipe, "texture", step, timestep, {"latents": ...})`.

        Returns:
            [`SparseTensor`]: The texture latent on the voxels of `shape_slat`.
        """
        flow = flow or self.texture_flow_1024
        shape = self.shape_decoder.normalize(shape_slat.feats)
        tex = self._sample_latent(
            flow, shape_slat.coords[:, 1:], cond, flow.in_channels - shape.shape[1], shape, generator, latents, callback_on_step_end,
            "texture", num_inference_steps=num_inference_steps, guidance_scale=guidance_scale, guidance_rescale=guidance_rescale,
            guidance_interval=guidance_interval, shift=shift)
        return shape_slat.replace(self.texture_decoder.denormalize(tex))

    @torch.no_grad()
    def decode_texture(self, tex_slat: SparseTensor, subs: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Decode a texture latent to PBR attributes on the surface voxels.

        Args:
            tex_slat ([`SparseTensor`]):
                The texture latent from [`~Trellis2Pipeline.sample_texture`].
            subs (`List[torch.Tensor]`):
                The subdivisions from [`~Trellis2Pipeline.decode_shape`], so that the texture lands on the voxels
                of the shape.

        Returns:
            `tuple`: The voxel coordinates `(N, 3)` and the attributes `(N, 6)` in `[0, 1]`: base colour, metallic,
            roughness and alpha.
        """
        with self.on_device(self.texture_decoder) as dec:
            out, _ = dec(tex_slat.replace(tex_slat.feats.to(dec.dtype)), guide_subs=subs, return_dict=False)
        return out.coords[:, 1:].cpu(), (out.feats.float() * 0.5 + 0.5).cpu()

    def _stage_arguments(self, pipeline_type: str, output_type: str, num_inference_steps, guidance_scale, latents,
                         callback_on_step_end) -> Tuple[dict, dict, dict]:
        """Keyword arguments for ``sample_structure``, ``sample_shape`` and ``sample_texture`` from the ``__call__``
        settings. A stage whose setting was not given gets no argument, so it keeps the original's default."""
        if output_type not in self.output_types:
            raise ValueError(f"unknown output_type {output_type!r}")
        steps = per_stage(num_inference_steps, self.stages, "num_inference_steps")
        # one number guides the geometry samplings; the texture sampling is unguided as released
        guidance = per_stage(guidance_scale, self.stages, "guidance_scale", plain=("structure", "shape", "shape_hr"))
        noise = per_stage(latents if latents is None or isinstance(latents, dict) else {"structure": latents}, self.stages, "latents")
        if "cascade" not in pipeline_type and any(isinstance(v, dict) and "shape_hr" in v
                                                  for v in (num_inference_steps, guidance_scale, latents)):
            raise ValueError(f'pipeline_type {pipeline_type!r} has no "shape_hr" sampling')
        names = {"num_inference_steps": steps, "guidance_scale": guidance, "latents": noise}
        callback = {} if callback_on_step_end is None else {"callback_on_step_end": callback_on_step_end}

        def of(stage: str, suffix: str = "") -> dict:
            return {name + suffix: values[stage] for name, values in names.items() if stage in values}

        return ({**of("structure"), **callback}, {**of("shape"), **of("shape_hr", "_hr"), **callback},
                {**of("texture"), **callback})

    def _finish(self, out: "Trellis2Output", output_type: str, face_count: Optional[int], texture_size: int, return_dict: bool):
        """The result of ``__call__`` from the raw output of every image."""
        if output_type == "mesh":
            count = 200_000 if face_count is None else face_count
            out = type(out)(meshes=[out.postprocess(i, count, texture_size, device=self.device) for i in range(len(out.raw_meshes))])
        elif output_type == "latent":
            out = type(out)(latents=out.latents)
        else:
            out.latents = None
        return out if return_dict else out.to_tuple()

    @torch.no_grad()
    def __call__(
        self,
        image,
        *,
        pipeline_type: str = "1024_cascade",
        num_inference_steps=None,
        guidance_scale=None,
        generator=None,
        latents=None,
        max_num_tokens: int = 49152,
        texture: bool = True,
        texture_size: int = 2048,
        output_type: str = "mesh",
        face_count: Optional[int] = None,
        return_dict: bool = True,
        callback_on_step_end: Optional[Callable] = None,
    ):
        """
        Generate a textured mesh from an image.

        Args:
            image (`PIL.Image.Image`, `np.ndarray`, `torch.Tensor` or a `list` of them):
                The image or images of the object. A list is generated one image after another. The alpha channel
                of an RGBA image is used as the object mask; other images get a mask from `background_remover` when
                the pipeline has one.
            pipeline_type (`str`, *optional*, defaults to `"1024_cascade"`):
                One of the original's four configurations: `"512"` (one shape sampling at 512), `"1024"` (one shape
                sampling at 1024 on a 64^3 structure), `"1024_cascade"` (512, then 1024) or `"1536_cascade"` (512,
                then up to 1536).
            num_inference_steps (`int` or `Dict[str, int]`, *optional*):
                The number of denoising steps of every sampling, or a dict naming stages among `"structure"`,
                `"shape"`, `"shape_hr"` (the cascade's second sampling) and `"texture"`. Stages that are not named
                keep the original's 12.
            guidance_scale (`float` or `Dict[str, float]`, *optional*):
                The classifier-free guidance scale. One number sets the structure and shape samplings, whose
                original value is 7.5; the texture sampling is unguided in the original and one number leaves it so.
                A dict names stages, `"texture"` included.
            generator (`torch.Generator` or `List[torch.Generator]`, *optional*):
                The source of the starting noise of every sampling. A list gives one generator per image.
            latents (`torch.Tensor` or `Dict[str, torch.Tensor]`, *optional*):
                Starting noise in place of `generator`, as a dict naming stages; a single tensor is the structure
                stage's. Only with a single image.
            max_num_tokens (`int`, *optional*, defaults to 49152):
                The token limit of the cascade's second sampling. See [`~Trellis2Pipeline.sample_shape`].
            texture (`bool`, *optional*, defaults to `True`):
                Whether to run the texture stage. Without it the mesh has no material.
            texture_size (`int`, *optional*, defaults to 2048):
                The side of the baked textures in pixels.
            output_type (`str`, *optional*, defaults to `"mesh"`):
                `"mesh"` returns finished meshes; the export step adds its time to the call. `"raw"` returns the
                decoders' output, to export yourself with
                [`~pipelines.trellis2.pipeline_trellis2.Trellis2Output.postprocess`]. `"latent"` returns the
                latents with nothing decoded.
            face_count (`int`, *optional*):
                The number of triangles of a finished mesh. `None` means 200,000.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return a [`~pipelines.trellis2.pipeline_trellis2.Trellis2Output`] or a tuple.
            callback_on_step_end (`Callable`, *optional*):
                A function called after every step of every sampling as
                `callback_on_step_end(pipe, stage, step, timestep, callback_kwargs)`, where `stage` is the name of
                the sampling, `step` its step index (restarting at 0 for each sampling) and `callback_kwargs` a dict
                with the current `latents`. It may return a dict with `latents` to replace them.

        The other sampling settings of the original (guidance rescale and interval, timestep shift) are not
        arguments of this call; use the stage methods to change them.

        Returns:
            [`~pipelines.trellis2.pipeline_trellis2.Trellis2Output`] or `tuple`:
            With `return_dict=True`, an output whose fields are filled according to `output_type`. Otherwise the
            tuple of its fields, `meshes` first.

        Examples:

        ```py
        >>> import PIL.Image
        >>> import torch
        >>> import sculptors as sc

        >>> pipe = sc.Pipeline.from_pretrained("microsoft/TRELLIS.2-4B", dtype="auto")
        >>> pipe.enable_model_cpu_offload("cuda")
        >>> image = PIL.Image.open("object.png")  # an RGBA cut-out
        >>> mesh = pipe(image=image, generator=torch.Generator("cpu").manual_seed(0)).meshes[0]
        >>> sc.export_to_glb(mesh, "object.glb")
        ```
        """
        if pipeline_type not in ("512", "1024", "1024_cascade", "1536_cascade"):
            raise ValueError(f"unknown pipeline_type {pipeline_type!r}")
        structure, shape, tex = self._stage_arguments(pipeline_type, output_type, num_inference_steps, guidance_scale, latents,
                                                      callback_on_step_end)
        images = self.processor.as_list(image)
        if latents is not None and len(images) != 1:
            raise ValueError("latents are the noise of one shape: pass a single image with them")
        out = Trellis2Output(raw_meshes=[], voxel_coords=[], voxel_attrs=[], resolutions=[], latents=[])
        for image, generator in zip(images, per_image(generator, len(images))):
            masks = self.remove_background([image])  # once for both conditioning sizes
            cond = self.encode_image(image, 512, masks)
            cond_hr = self.encode_image(image, 1024, masks) if pipeline_type != "512" else None
            coords, _ = self.sample_structure(cond, 64 if pipeline_type == "1024" else 32, generator=generator, **structure)
            if pipeline_type == "512":
                slat, resolution = self.sample_shape(cond, coords, generator=generator, **shape)
                tex_flow, tex_cond = self.texture_flow_512, cond
            elif pipeline_type == "1024":
                slat, resolution = self.sample_shape(cond_hr, coords, generator=generator, flow=self.shape_flow_1024, **shape)
                tex_flow, tex_cond = self.texture_flow_1024, cond_hr
            else:
                target = 1024 if pipeline_type == "1024_cascade" else 1536
                slat, resolution = self.sample_shape(cond, coords, cond_hr, target, max_num_tokens, generator=generator, **shape)
                tex_flow, tex_cond = self.texture_flow_1024, cond_hr
            tex_slat = self.sample_texture(tex_cond, slat, tex_flow, generator=generator, **tex) if texture else None
            self._decode(out, slat, tex_slat, resolution, output_type)
        return self._finish(out, output_type, face_count, texture_size, return_dict)

    def _decode(self, out: "Trellis2Output", slat: SparseTensor, tex_slat: Optional[SparseTensor], resolution: int,
                output_type: str) -> None:
        """Add one image's result to ``out``: its latents, or its raw mesh and voxels."""
        if output_type == "latent":
            out.latents.append({"shape": slat, "texture": tex_slat})
            return
        mesh, subs, _ = self.decode_shape(slat, resolution)
        out.raw_meshes.append(mesh)
        out.resolutions.append(resolution)
        if tex_slat is not None:
            coords, attrs = self.decode_texture(tex_slat, subs)
            out.voxel_coords.append(coords)
            out.voxel_attrs.append(attrs)
