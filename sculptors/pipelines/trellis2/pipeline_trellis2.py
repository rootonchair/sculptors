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
from ...samplers import FlowMatchEulerSampler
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
    """With ``output_type="raw"``, the decoders' output before the export step: ``raw_meshes`` (geometry in
    [-0.5, 0.5]^3, z up, millions of triangles, with open and non-manifold edges), and per mesh ``voxel_coords``
    (N, 3) and ``voxel_attrs`` (N, 6): PBR attributes in [0, 1] on a ``resolutions[i]``^3 grid over the same
    cube, laid out as ``PBR_LAYOUT`` (base colour, metallic, roughness, alpha). ``postprocess`` turns one of
    them into a finished mesh, which is what ``output_type="mesh"`` returns in ``meshes``."""

    raw_meshes: Optional[List[Mesh]] = None
    voxel_coords: Optional[List[torch.Tensor]] = None
    voxel_attrs: Optional[List[torch.Tensor]] = None
    resolutions: Optional[List[int]] = None

    def postprocess(self, index: int = 0, face_count: int = 200_000, texture_size: int = 2048, remesh: Optional[int] = 512,
                    project: float = 0.5, uv_method: Optional[str] = None, common_frame: bool = True, device=None) -> Mesh:
        """A textured, export-ready mesh from the raw mesh and the PBR voxels of shape ``index``.

        The raw mesh has open and non-manifold edges that no edge collapse gets through, so it is first rebuilt
        as a closed surface on a ``remesh``^3 grid (``geom.watertight``: thin sheets become thin solids, about
        one grid cell thicker), then simplified to ``face_count`` triangles (``geom.decimate``) and small
        floating pieces are dropped; its vertices are then moved the fraction ``project`` of the way back to the
        raw surface. ``remesh=None`` skips the rebuild; simplification then falls back to
        vertex clustering, which breaks thin parts up. The result is UV-unwrapped (``geom.uv_unwrap``) and base
        colour, metallic and roughness are baked from the voxels into ``texture_size`` textures, each texel read
        at the closest point of the raw mesh as in the original.
        ``common_frame`` puts the result in the frame of every finished mesh: y up as the original's export
        turns it, and scaled to [-1, 1]^3. False keeps the model's frame, z up in [-0.5, 0.5]^3.
        ``device``: where the mesh work and the baking run (default: the mesh's device).
        Without a texture stage the mesh has no material.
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
    """Image -> mesh with PBR attributes on voxels.

    Components: ``processor``, ``image_encoder`` (DINOv3 from ``transformers``), the structure stage
    (``structure_flow``, ``structure_decoder``), the shape stage (``shape_flow_512``, ``shape_flow_1024``,
    ``shape_decoder``), the texture stage (``texture_flow_512``, ``texture_flow_1024``, ``texture_decoder``),
    ``sampler`` and an optional ``background_remover``. A pipeline holding only the structure stage, or
    no texture stage, can run the stages it has.
    """

    component_names = ("processor", "image_encoder", "structure_flow", "structure_decoder", "shape_flow_512", "shape_flow_1024",
                       "shape_decoder", "texture_flow_512", "texture_flow_1024", "texture_decoder", "sampler", "background_remover")
    optional_components = ("shape_flow_512", "shape_flow_1024", "shape_decoder", "texture_flow_512", "texture_flow_1024",
                           "texture_decoder", "background_remover")
    output_types = ("mesh", "raw", "latent")
    stages = ("structure", "shape", "shape_hr", "texture")  # shape_hr: the second sampling of the cascade types

    def __init__(self, processor, image_encoder, structure_flow, structure_decoder, sampler, shape_flow_512=None,
                 shape_flow_1024=None, shape_decoder=None, texture_flow_512=None, texture_flow_1024=None, texture_decoder=None,
                 background_remover=None):
        self.register_components(
            processor=processor, image_encoder=image_encoder, structure_flow=structure_flow, structure_decoder=structure_decoder,
            shape_flow_512=shape_flow_512, shape_flow_1024=shape_flow_1024, shape_decoder=shape_decoder,
            texture_flow_512=texture_flow_512, texture_flow_1024=texture_flow_1024, texture_decoder=texture_decoder,
            sampler=sampler, background_remover=background_remover)

    @torch.no_grad()
    def encode_image(self, image, size: int = 512, masks: Optional[list] = None) -> torch.Tensor:
        """Image(s) -> conditioning tokens (B, 5 + (size / 16)^2, D) at one conditioning size.

        As in the original these are the last layer's tokens before the encoder's own final norm,
        normalised without learned scale: class token, register tokens and patches. ``masks``: foreground masks
        already computed with ``remove_background`` (one per image, None to use the image's alpha)."""
        images = self.processor.as_list(image)
        inputs = self.processor(images=images, masks=self.remove_background(images) if masks is None else masks, size=size)
        with self.on_device(self.image_encoder) as enc:
            hidden = enc(inputs.pixel_values.to(self.device, enc.dtype), output_hidden_states=True).hidden_states[-1]
        return F.layer_norm(hidden.float(), hidden.shape[-1:]).to(hidden.dtype)

    def _sample(self, model, latents: torch.Tensor, cond, coords: torch.Tensor, num_inference_steps: int,
                guidance_scale: float, guidance_rescale: float, guidance_interval: Sequence[float], shift: float,
                callback: Optional[Callable] = None, sparse: bool = False, stage: str = "") -> torch.Tensor:
        self.sampler.set_timesteps(num_inference_steps, device=latents.device, shift=shift)
        cond = cond.to(latents.device) if torch.is_tensor(cond) else tuple(c.to(latents.device) for c in cond)

        def run(c):  # a tuple is (image tokens, features projected onto the voxels)
            return (model(latents, t, c, coords) if torch.is_tensor(c) else model(latents, t, c[0], coords, c[1])).to(latents.dtype)

        # The same schedule in float64, as the original computes it. One of its values lands exactly on the edge
        # of the guidance interval (0.6 with shift 3), so float32 rounding would decide whether that step is guided.
        # With the Euler sampler the timestep and the step size are also taken from it, which makes every step
        # equal to the original's to the last bit; any other sampler steps on its own float32 schedule.
        sigmas = np.linspace(1, 0, num_inference_steps + 1)
        sigmas = (shift * sigmas / (1 + (shift - 1) * sigmas)).tolist()
        exact = type(self.sampler) is FlowMatchEulerSampler and len(self.sampler.timesteps) == num_inference_steps
        for i, t in enumerate(self.sampler.timesteps):
            sigma = sigmas[i]
            if exact:
                t = torch.tensor([self.sampler.config["timestep_scale"] * sigma], device=latents.device, dtype=torch.float32)[0]
            pred = guided_velocity(run, latents, sigma, cond, guidance_scale, guidance_rescale, guidance_interval, sparse)
            if exact:
                latents = latents - (sigma - sigmas[i + 1]) * pred
            else:
                latents = self.sampler.step(pred, t, latents).prev_sample
            if callback is not None:
                latents = (callback(self, stage, i, t, {"latents": latents}) or {}).get("latents", latents)
        return latents

    @torch.no_grad()
    def sample_structure(self, cond: torch.Tensor, resolution: int = 32, num_inference_steps: int = 12, guidance_scale: float = 7.5,
                         guidance_rescale: float = 0.7, guidance_interval: Sequence[float] = (0.6, 1.0), shift: float = 5.0,
                         generator: Optional[torch.Generator] = None, latents: Optional[torch.Tensor] = None,
                         callback_on_step_end: Optional[Callable] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Conditioning tokens of one image -> (occupied voxel coordinates (N, 3) on a ``resolution``^3 grid, structure latent).

        ``latents``: starting noise (1, C, R, R, R) instead of drawing it from ``generator``.
        ``callback_on_step_end``: ``fn(pipe, stage, step, timestep, {"latents"})``, here with stage ``"structure"``.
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
            occupied = decoder(latents) > 0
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
            def call(x, t, c, xyz, *projected):
                return model(x if concat is None else torch.cat([x, concat[None].to(x)], -1), t, c, xyz, *projected)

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
        """Occupied voxels -> (shape latent on a ``resolution // 16`` grid, the resolution it decodes at).

        Without ``cond_hr`` the latent is sampled once on ``coords`` with ``flow``: the 512 model by default
        (``coords`` on a 32^3 grid), or ``shape_flow_1024`` with ``coords`` on a 64^3 grid and the 1024 tokens as ``cond``.
        With ``cond_hr`` (tokens of the 1024 image) it is a cascade: the 512 latent is upsampled through
        the decoder to find the surface more finely, and the 1024 model samples again on those voxels.
        If they exceed ``max_num_tokens``, the resolution drops in steps of 128, down to 1024 at least.
        ``cond_hr`` may be a function ``(voxels (N, 3), resolution) -> conditioning`` for a conditioning that
        depends on the voxels.
        ``latents`` / ``latents_hr``: starting noise (N, C) for the two samplings.
        ``num_inference_steps_hr`` / ``guidance_scale_hr``: for the cascade's second sampling, the first one's by default.
        The callback gets the stage ``"shape"``, and ``"shape_hr"`` for the cascade's second sampling.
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
        """Shape latent -> (mesh in [-0.5, 0.5]^3, the decoder's subdivisions for the texture decoder, its raw output)."""
        with self.on_device(self.shape_decoder) as dec:
            raw, subs = dec(slat.replace(slat.feats.to(dec.dtype)))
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
        """Texture latent on the voxels of ``shape_slat``, conditioned on it and on the image tokens ``cond``."""
        flow = flow or self.texture_flow_1024
        shape = self.shape_decoder.normalize(shape_slat.feats)
        tex = self._sample_latent(
            flow, shape_slat.coords[:, 1:], cond, flow.in_channels - shape.shape[1], shape, generator, latents, callback_on_step_end,
            "texture", num_inference_steps=num_inference_steps, guidance_scale=guidance_scale, guidance_rescale=guidance_rescale,
            guidance_interval=guidance_interval, shift=shift)
        return shape_slat.replace(self.texture_decoder.denormalize(tex))

    @torch.no_grad()
    def decode_texture(self, tex_slat: SparseTensor, subs: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Texture latent -> (voxel coordinates (N, 3), PBR attributes (N, 6) in [0, 1]) on the shape's fine voxels."""
        with self.on_device(self.texture_decoder) as dec:
            out, _ = dec(tex_slat.replace(tex_slat.feats.to(dec.dtype)), guide_subs=subs)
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
        Args:
            image: one image (PIL, array or tensor) or a list; a list is generated one image after another.
                RGBA images use their alpha as the object mask; other images get one from the
                ``background_remover`` component when the pipeline has it.
            pipeline_type: ``"512"`` (one sampling at 512), ``"1024"`` (one sampling at 1024 on a 64^3 structure),
                ``"1024_cascade"`` (512 then 1024, the original's default) or ``"1536_cascade"``.
            num_inference_steps: steps of every sampling, or a dict naming ``structure``, ``shape``, ``shape_hr``
                (the cascade's second sampling) and ``texture``. Default: the original's 12 each.
            guidance_scale: guidance of the structure and shape samplings, or a dict naming stages. Default: the
                original's 7.5. The texture sampling is unguided in the original and one number leaves it so;
                ``{"texture": ...}`` changes it.
            generator: one generator, or one per image.
            latents: starting noise as a dict naming stages (or one tensor: the structure stage's), for one image.
            max_num_tokens: token limit of the cascade's second sampling; see ``sample_shape``.
            texture: also run the texture stage. Without it the mesh has no material.
            texture_size: side of the baked textures in pixels.
            output_type: ``"mesh"``: finished meshes in ``.meshes``, see ``Trellis2Output.postprocess``; the
                export step adds its time to the call. ``"raw"``: the decoders' output, for exporting yourself
                with other settings. ``"latent"``: per image ``{"shape": ..., "texture": ...}``, nothing decoded.
            face_count: triangles of a finished mesh. None means 200,000.
            callback_on_step_end: ``fn(pipe, stage, step, timestep, {"latents"})`` after every step of every sampling;
                ``step`` restarts at 0 for each sampling. May return ``{"latents": ...}``.

        Other sampling settings (rescale, interval, shift) are the original's; call the stage methods to change them.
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
