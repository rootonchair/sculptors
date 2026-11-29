"""TRELLIS.2: one image -> a textured mesh, in three flow-matching stages on voxels.

Port of https://github.com/microsoft/TRELLIS.2 (MIT). Stage 1 samples a 16^3 structure
latent and decodes it to the occupied voxels; stage 2 samples a shape latent on those
voxels and decodes it to a mesh; stage 3 samples a texture latent and decodes it to
PBR attributes on the surface voxels.

The three stages are checked against the original (see the README). The output is a mesh plus
PBR attributes on voxels; baking those into textures is not ported yet.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from ...core.mesh import Mesh
from ...geom.dual_grid import flexible_dual_grid_to_mesh
from ...hub.pipeline_utils import Pipeline, PipelineOutput
from ...sparse.tensor import SparseTensor
from ...utils.torch_utils import randn_tensor
from ..image_conditioning import ImageConditionMixin

SIGMA_MIN = 1e-5  # of the original's flow: x_t = (1 - t) x_0 + (sigma_min + (1 - sigma_min) t) noise


def guided_velocity(model: Callable[[torch.Tensor], torch.Tensor], sample: torch.Tensor, sigma: float, cond: torch.Tensor,
                    guidance_scale: float, guidance_rescale: float = 0.0, guidance_interval: Sequence[float] = (0.0, 1.0)
                    ) -> torch.Tensor:
    """The original's guidance: classifier-free guidance only while ``sigma`` is inside ``guidance_interval``,
    against an all-zero image embedding, with the predicted clean sample rescaled to the spread of the
    conditional one (``guidance_rescale``). ``model(context) -> velocity`` for the current sample."""
    if guidance_scale == 1 or not guidance_interval[0] <= sigma <= guidance_interval[1]:
        return model(cond)
    pos, neg = model(cond), model(torch.zeros_like(cond))
    pred = guidance_scale * pos + (1 - guidance_scale) * neg
    if guidance_rescale > 0:
        noise_level = SIGMA_MIN + (1 - SIGMA_MIN) * sigma
        dims = tuple(range(1, sample.ndim))

        def clean(v):
            return (1 - SIGMA_MIN) * sample - noise_level * v

        x0 = clean(pred)
        x0 = x0 * (guidance_rescale * clean(pos).std(dims, keepdim=True) / x0.std(dims, keepdim=True) + (1 - guidance_rescale))
        pred = ((1 - SIGMA_MIN) * sample - x0) / noise_level
    return pred


PBR_LAYOUT = {"base_color": slice(0, 3), "metallic": slice(3, 4), "roughness": slice(4, 5), "alpha": slice(5, 6)}
VOXEL_MARGIN = 0.5  # how far outside its voxel a dual vertex may sit, in voxels


@dataclass
class Trellis2Output(PipelineOutput):
    """``meshes``: geometry in [-0.5, 0.5]^3. ``voxel_coords`` (N, 3) and ``voxel_attrs`` (N, 6) per mesh: PBR
    attributes in [0, 1] on a ``resolution``^3 grid over the same cube, laid out as ``PBR_LAYOUT``
    (base colour, metallic, roughness, alpha). ``resolutions``: the grid size of each mesh."""

    meshes: List[Mesh]
    voxel_coords: List[torch.Tensor]
    voxel_attrs: List[torch.Tensor]
    resolutions: List[int]


class Trellis2Pipeline(ImageConditionMixin, Pipeline):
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

    def __init__(self, processor, image_encoder, structure_flow, structure_decoder, sampler, shape_flow_512=None,
                 shape_flow_1024=None, shape_decoder=None, texture_flow_512=None, texture_flow_1024=None, texture_decoder=None,
                 background_remover=None):
        self.register_components(
            processor=processor, image_encoder=image_encoder, structure_flow=structure_flow, structure_decoder=structure_decoder,
            shape_flow_512=shape_flow_512, shape_flow_1024=shape_flow_1024, shape_decoder=shape_decoder,
            texture_flow_512=texture_flow_512, texture_flow_1024=texture_flow_1024, texture_decoder=texture_decoder,
            sampler=sampler, background_remover=background_remover)

    @torch.no_grad()
    def encode_image(self, image, size: int = 512) -> torch.Tensor:
        """Image(s) -> conditioning tokens (B, 5 + (size / 16)^2, D) at one conditioning size.

        As in the original these are the last layer's tokens before the encoder's own final norm,
        normalised without learned scale: class token, register tokens and patches."""
        images = self.processor.as_list(image)
        inputs = self.processor(images=images, masks=self.remove_background(images), size=size)
        with self.on_device(self.image_encoder) as enc:
            hidden = enc(inputs.pixel_values.to(self.device, enc.dtype), output_hidden_states=True).hidden_states[-1]
        return F.layer_norm(hidden.float(), hidden.shape[-1:]).to(hidden.dtype)

    def _sample(self, model, latents: torch.Tensor, cond: torch.Tensor, coords: torch.Tensor, num_inference_steps: int,
                guidance_scale: float, guidance_rescale: float, guidance_interval: Sequence[float], shift: float,
                callback: Optional[Callable] = None) -> torch.Tensor:
        self.sampler.set_timesteps(num_inference_steps, device=latents.device, shift=shift)
        cond = cond.to(latents.device)
        # The same schedule in float64, as the original computes it: one of its values lands exactly on the
        # edge of the guidance interval (0.6 with shift 3), so float32 rounding would decide whether that step is guided.
        sigmas = np.linspace(1, 0, num_inference_steps + 1)
        sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
        for i, t in enumerate(self.sampler.timesteps):
            sigma = float(sigmas[i])
            pred = guided_velocity(lambda c: model(latents, t, c, coords).to(latents.dtype), latents, sigma, cond,
                                   guidance_scale, guidance_rescale, guidance_interval)
            latents = self.sampler.step(pred, t, latents).prev_sample
            if callback is not None:
                latents = (callback(self, i, t, {"latents": latents}) or {}).get("latents", latents)
        return latents

    @torch.no_grad()
    def sample_structure(self, cond: torch.Tensor, resolution: int = 32, num_inference_steps: int = 12, guidance_scale: float = 7.5,
                         guidance_rescale: float = 0.7, guidance_interval: Sequence[float] = (0.6, 1.0), shift: float = 5.0,
                         generator: Optional[torch.Generator] = None, latents: Optional[torch.Tensor] = None,
                         callback_on_step_end: Optional[Callable] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Conditioning tokens of one image -> (occupied voxel coordinates (N, 3) on a ``resolution``^3 grid, structure latent).

        ``latents``: starting noise (1, C, R, R, R) instead of drawing it from ``generator``.
        """
        flow = self.structure_flow
        r, device = flow.resolution, self.device
        if latents is None:
            latents = randn_tensor((1, flow.in_channels, r, r, r), generator, device, torch.float32)
        tokens = latents.to(device, torch.float32).flatten(2).transpose(1, 2)
        g = torch.arange(r, device=device)
        coords = torch.stack(torch.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
        with self.on_device(flow) as model:
            tokens = self._sample(model, tokens, cond, coords, num_inference_steps, guidance_scale, guidance_rescale,
                                  guidance_interval, shift, callback_on_step_end)
        latents = tokens.transpose(1, 2).reshape(1, flow.in_channels, r, r, r)
        with self.on_device(self.structure_decoder) as decoder:
            occupied = decoder(latents) > 0
        ratio = occupied.shape[-1] // resolution
        if ratio > 1:  # a coarse voxel is occupied when any of its fine voxels is
            occupied = F.max_pool3d(occupied.float(), ratio, ratio) > 0.5
        return occupied[0, 0].nonzero().int(), latents

    # -- stage 2: shape -------------------------------------------------------
    def _sample_latent(self, flow, coords: torch.Tensor, cond: torch.Tensor, channels: int, concat: Optional[torch.Tensor],
                       generator, latents, callback, **sampling) -> torch.Tensor:
        """Normalised latent (N, channels) on the voxels ``coords`` (N, 3); ``concat`` (N, C) is appended to every model input."""
        if latents is None:
            latents = randn_tensor((coords.shape[0], channels), generator, self.device, torch.float32)
        tokens = latents.to(self.device, torch.float32)[None]
        coords = coords.to(self.device)
        with self.on_device(flow) as model:
            def call(x, t, c, xyz):
                return model(x if concat is None else torch.cat([x, concat[None].to(x)], -1), t, c, xyz)

            tokens = self._sample(call, tokens, cond, coords, callback=callback, **sampling)
        return tokens[0]

    @torch.no_grad()
    def sample_shape(self, cond: torch.Tensor, coords: torch.Tensor, cond_hr: Optional[torch.Tensor] = None, resolution: int = 1024,
                     max_num_tokens: int = 49152, num_inference_steps: int = 12, guidance_scale: float = 7.5,
                     guidance_rescale: float = 0.5, guidance_interval: Sequence[float] = (0.6, 1.0), shift: float = 3.0,
                     generator: Optional[torch.Generator] = None, latents: Optional[torch.Tensor] = None,
                     latents_hr: Optional[torch.Tensor] = None, callback_on_step_end: Optional[Callable] = None
                     ) -> Tuple[SparseTensor, int]:
        """Occupied voxels -> (shape latent on a ``resolution // 16`` grid, the resolution it decodes at).

        Without ``cond_hr`` the latent is sampled once with the 512 model on ``coords`` (a 32^3 grid).
        With ``cond_hr`` (tokens of the 1024 image) it is a cascade: the 512 latent is upsampled through
        the decoder to find the surface more finely, and the 1024 model samples again on those voxels.
        If they exceed ``max_num_tokens``, the resolution drops in steps of 128, down to 1024 at least.
        ``latents`` / ``latents_hr``: starting noise (N, C) for the two samplings.
        """
        sampling = dict(num_inference_steps=num_inference_steps, guidance_scale=guidance_scale, guidance_rescale=guidance_rescale,
                        guidance_interval=guidance_interval, shift=shift)
        decoder = self.shape_decoder
        channels = self.shape_flow_512.in_channels
        low = self._sample_latent(self.shape_flow_512, coords, cond, channels, None, generator, latents, callback_on_step_end, **sampling)
        lr_resolution = 512
        batch = torch.zeros(coords.shape[0], 1, dtype=torch.int32, device=self.device)
        slat = SparseTensor(torch.cat([batch, coords.to(self.device).int()], 1), decoder.denormalize(low), lr_resolution // 16)
        if cond_hr is None:
            return slat, lr_resolution
        with self.on_device(decoder) as dec:
            fine = dec.upsample(slat.replace(slat.feats.to(dec.dtype)), 4)[:, 1:]  # on the lr_resolution grid
        while True:
            hr_coords = torch.unique(((fine + 0.5) / lr_resolution * (resolution // 16)).int(), dim=0)
            if hr_coords.shape[0] < max_num_tokens or resolution == 1024:
                break
            resolution -= 128
        high = self._sample_latent(self.shape_flow_1024, hr_coords, cond_hr, channels, None, generator, latents_hr,
                                   callback_on_step_end, **sampling)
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
            num_inference_steps=num_inference_steps, guidance_scale=guidance_scale, guidance_rescale=guidance_rescale,
            guidance_interval=guidance_interval, shift=shift)
        return shape_slat.replace(self.texture_decoder.denormalize(tex))

    @torch.no_grad()
    def decode_texture(self, tex_slat: SparseTensor, subs: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Texture latent -> (voxel coordinates (N, 3), PBR attributes (N, 6) in [0, 1]) on the shape's fine voxels."""
        with self.on_device(self.texture_decoder) as dec:
            out, _ = dec(tex_slat.replace(tex_slat.feats.to(dec.dtype)), guide_subs=subs)
        return out.coords[:, 1:].cpu(), (out.feats.float() * 0.5 + 0.5).cpu()

    @torch.no_grad()
    def __call__(self, image, pipeline_type: str = "1024_cascade", generator: Optional[torch.Generator] = None,
                 max_num_tokens: int = 49152, texture: bool = True, return_dict: bool = True):
        """
        Args:
            image: one image (PIL, array or tensor). RGBA images use their alpha as the object mask.
            pipeline_type: ``"512"`` (one sampling at 512), ``"1024"`` (one sampling at 1024 on a 64^3 structure),
                ``"1024_cascade"`` (512 then 1024, the original's default) or ``"1536_cascade"``.
            max_num_tokens: token limit of the cascade's second sampling; see ``sample_shape``.
            texture: also run the texture stage. Without it ``voxel_coords`` and ``voxel_attrs`` are empty.

        Sampling settings are the original's defaults; call the stage methods to change them.
        """
        if pipeline_type not in ("512", "1024", "1024_cascade", "1536_cascade"):
            raise ValueError(f"unknown pipeline_type {pipeline_type!r}")
        if len(self.processor.as_list(image)) != 1:
            raise ValueError("TRELLIS.2 generates one shape per call: pass a single image")
        cond = self.encode_image(image, 512)
        cond_hr = self.encode_image(image, 1024) if pipeline_type != "512" else None
        coords, _ = self.sample_structure(cond, 64 if pipeline_type == "1024" else 32, generator=generator)
        if pipeline_type == "512":
            slat, resolution = self.sample_shape(cond, coords, generator=generator)
            tex_flow, tex_cond = self.texture_flow_512, cond
        elif pipeline_type == "1024":
            raise NotImplementedError("pipeline_type '1024' (single sampling on a 64^3 structure) is not ported yet")
        else:
            target = 1024 if pipeline_type == "1024_cascade" else 1536
            slat, resolution = self.sample_shape(cond, coords, cond_hr, target, max_num_tokens, generator=generator)
            tex_flow, tex_cond = self.texture_flow_1024, cond_hr
        mesh, subs, _ = self.decode_shape(slat, resolution)
        voxel_coords, voxel_attrs = [], []
        if texture:
            c, a = self.decode_texture(self.sample_texture(tex_cond, slat, tex_flow, generator=generator), subs)
            voxel_coords, voxel_attrs = [c], [a]
        out = Trellis2Output([mesh], voxel_coords, voxel_attrs, [resolution])
        return out if return_dict else out.to_tuple()
