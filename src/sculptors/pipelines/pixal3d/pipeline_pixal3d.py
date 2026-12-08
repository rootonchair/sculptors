"""Pixal3D: image -> mesh with PBR attributes, with image features aligned to the voxels.

Port of ``Pixal3DImageTo3DPipeline`` and ``inference.py`` from https://github.com/TencentARC/Pixal3D (MIT).
It is TRELLIS.2 (same decoders, same schedulers, same three stages) with one change to the conditioning: every
voxel token also receives the image features found where that voxel lands in the picture, for a pinhole
camera in front of the object. From the second stage on these are DINOv3 patch features concatenated with
the same features upsampled by NAF. The generated shape therefore lines up with the input image.

The pipeline does not inherit from ``Trellis2Pipeline``: as in diffusers, a pipeline is read in one file. What
the two share is copied here under a ``# Copied from`` comment, and ``tests/test_copies.py`` keeps the copies
identical to their source.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple, Union

import numpy as np
import PIL.Image
import torch
import torch.nn.functional as F

from ...schedulers import FlowMatchEulerScheduler
from ...sparse.tensor import SparseTensor
from ...utils import logging
from ...utils.mesh import Mesh
from ...utils.torch_utils import randn_tensor
from ..outputs import ImageTo3DOutput
from ..pipeline_utils import ImageTo3DPipeline, per_image, per_stage
from .mesh_processor import Pixal3DMeshProcessor

logger = logging.get_logger(__name__)
SIGMA_MIN = 1e-5  # of the original's flow: x_t = (1 - t) x_0 + (sigma_min + (1 - sigma_min) t) noise

DEFAULT_FOV = 0.8575560450553894  # radians; the original's default horizontal field of view
_TO_BLENDER = ((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0))


def camera_distance(fov: float, mesh_scale: float = 1.0, image_resolution: int = 512) -> float:
    """Distance at which the unit cube's middle slice spans the image width, for a horizontal ``fov`` in radians.

    The arithmetic follows the original's ``distance_from_fov``: the grid corner (-1, 0, 0) must land on pixel 0."""
    f_pixels = float((16.0 / torch.tan(torch.tensor(fov / 2.0)) * image_resolution / 32.0).item())
    xw = float((torch.tensor([-1.0, 0.0, 0.0]) @ torch.tensor(_TO_BLENDER).T / mesh_scale / 2)[0])
    return f_pixels * xw / (0 - image_resolution / 2.0)


def project_voxels(coords: torch.Tensor, grid_resolution: int, fov: float, distance: float, mesh_scale: float = 1.0,
                   image_resolution: int = 512) -> torch.Tensor:
    """Voxels (N, 3) of a ``grid_resolution``^3 grid -> where they land in the image, (N, 2) as (x, y) in [-1, 1].

    The grid spans [-0.5, 0.5]^3 / ``mesh_scale`` with its nodes on the voxel indices, z up; the camera sits at
    ``distance`` on the -y axis and looks at the origin (a Blender camera with a 32 mm sensor), as in the original."""
    device = coords.device
    pts = torch.linspace(-1, 1, grid_resolution, device=device)[coords.long()] @ torch.tensor(_TO_BLENDER, device=device).T
    pts = pts / torch.tensor([mesh_scale], device=device) / 2
    cam_to_world = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, -distance], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
                                device=device)
    cam = (torch.cat([pts, torch.ones_like(pts[:, :1])], -1) @ torch.linalg.inv(cam_to_world).T)[:, :3]
    f_pixels = 16.0 / torch.tan(torch.tensor([fov], device=device) / 2.0) * image_resolution / 32.0
    x = f_pixels * cam[:, 0] / (-cam[:, 2] + 1e-8) + image_resolution / 2.0
    y = -(f_pixels * cam[:, 1] / (-cam[:, 2] + 1e-8)) + image_resolution / 2.0
    return (torch.stack([x, y], -1) + 0.5) / image_resolution * 2 - 1


def _bilinear(points: torch.Tensor, height: int, width: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """The four pixels (N, 4, 2) as (row, column) and weights (N, 4) of ``grid_sample`` with border padding."""
    x = (((points[:, 0] + 1) * width - 1) / 2).clamp(0, width - 1)
    y = (((points[:, 1] + 1) * height - 1) / 2).clamp(0, height - 1)
    x0, y0 = x.floor(), y.floor()
    fx, fy = x - x0, y - y0
    x0, y0 = x0.long(), y0.long()
    x1, y1 = (x0 + 1).clamp(max=width - 1), (y0 + 1).clamp(max=height - 1)
    pixels = torch.stack([torch.stack([y0, x0], -1), torch.stack([y0, x1], -1), torch.stack([y1, x0], -1), torch.stack([y1, x1], -1)], 1)
    return pixels, torch.stack([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy], 1)


# Copied from sculptors.pipelines.trellis2.pipeline_trellis2._spread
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


# Copied from sculptors.pipelines.trellis2.pipeline_trellis2.guided_velocity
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


@dataclass
class Pixal3DOutput(ImageTo3DOutput):
    """
    Output of [`Pixal3DPipeline`].

    The model's own frame, in which `raw_meshes` are given, has the image's right as +x, its up as +y and the
    camera on +z.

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


class Pixal3DPipeline(ImageTo3DPipeline):
    """
    Pipeline for image-to-3D generation with Pixal3D. It generates a mesh with PBR textures whose shape lines
    up with the input image.

    Pixal3D is TRELLIS.2 with one change to the conditioning: every voxel token also receives the image
    features found where that voxel lands in the picture, for a pinhole camera in front of the object. From the
    shape stage on, these are DINOv3 patch features concatenated with the same features upsampled by NAF. The
    three stages, the decoders and the export step are those of [`Trellis2Pipeline`].

    This pipeline inherits from [`ImageTo3DPipeline`]. Check [`Pipeline`] for the methods shared by all pipelines
    (loading, saving, moving between devices).

    Args:
        image_processor ([`Pixal3DImageProcessor`]):
            Crops the image to the object, puts it on black and normalises it for the image encoder.
        image_encoder (`transformers.DINOv3ViTModel`):
            The image encoder. The image is encoded at 512 pixels and at 1024.
        structure_transformer ([`Trellis2FlowTransformer`]):
            The flow transformer of the structure stage, on a dense 16^3 grid.
        structure_decoder ([`Trellis2StructureDecoder`]):
            Decodes the structure latent to occupancy on a 64^3 grid.
        scheduler ([`FlowMatchEulerScheduler`]):
            The scheduler used with every flow transformer.
        feature_upsampler ([`NAFUpsampler`]):
            Upsamples the image encoder's patch features, guided by the image.
        shape_transformer_512 ([`Trellis2FlowTransformer`], *optional*):
            The flow transformer of the first shape sampling, at 512.
        shape_transformer_1024 ([`Trellis2FlowTransformer`], *optional*):
            The flow transformer of the second shape sampling, at 1024 and above.
        shape_decoder ([`Trellis2SparseDecoder`], *optional*):
            Decodes the shape latent to a flexible dual grid, which becomes the raw mesh.
        texture_transformer_512 ([`Trellis2FlowTransformer`], *optional*):
            A flow transformer of the texture stage at 512. The released weights have none.
        texture_transformer_1024 ([`Trellis2FlowTransformer`], *optional*):
            The flow transformer of the texture stage.
        texture_decoder ([`Trellis2SparseDecoder`], *optional*):
            Decodes the texture latent to PBR attributes on the surface voxels.
        background_remover ([`BackgroundRemoverMixin`], *optional*):
            Gives images without an alpha channel their object mask, for example [`BiRefNet`].
    """

    _optional_components = ("shape_transformer_512", "shape_transformer_1024", "shape_decoder", "texture_transformer_512", "texture_transformer_1024",
                           "texture_decoder", "background_remover")
    output_types = ("mesh", "raw", "latent")
    stages = ("structure", "shape", "shape_hr", "texture")  # shape_hr: the second sampling of the cascade

    def __init__(self, image_processor, image_encoder, structure_transformer, structure_decoder, scheduler, feature_upsampler, shape_transformer_512=None,
                 shape_transformer_1024=None, shape_decoder=None, texture_transformer_512=None, texture_transformer_1024=None, texture_decoder=None,
                 background_remover=None):
        super().__init__()
        self.register_modules(
            image_processor=image_processor, image_encoder=image_encoder, structure_transformer=structure_transformer, structure_decoder=structure_decoder,
            scheduler=scheduler, feature_upsampler=feature_upsampler, shape_transformer_512=shape_transformer_512, shape_transformer_1024=shape_transformer_1024,
            shape_decoder=shape_decoder, texture_transformer_512=texture_transformer_512, texture_transformer_1024=texture_transformer_1024,
            texture_decoder=texture_decoder, background_remover=background_remover)
        self.mesh_processor = Pixal3DMeshProcessor()  # decoders' output to finished mesh; built here, not loaded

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
    def encode_image(self, image, size: int = 512, masks: Optional[list] = None, upsample: Optional[int] = None) -> dict:
        """
        Encode one image into what the conditioning of a stage is read from.

        Args:
            image (`PIL.Image.Image`, `np.ndarray` or `torch.Tensor`):
                The image.
            size (`int`, *optional*, defaults to 512):
                The side the image is resized to.
            masks (`list`, *optional*):
                A one-element list with the foreground mask already computed with `remove_background`.
            upsample (`int`, *optional*):
                The side of the upsampled feature map. When given, the upsampler's queries and keys are computed
                too. The structure stage does not use upsampled features.

        Returns:
            `dict`: `global`, the class and register tokens of shape `(1, 5, 1024)`; `patches`, the patch features
            of shape `(1, 1024, size / 16, size / 16)`; `size`; and with `upsample`, the upsampler's `queries` and
            `keys`.
        """
        images = self.image_processor.as_list(image)
        if len(images) != 1:
            raise ValueError("Pixal3D conditions on a single image")
        mask = (self.remove_background(images) if masks is None else masks)[0]
        cfg = self.image_processor.config
        arr = np.asarray(self.image_processor.prepare(images[0], mask).resize((size, size), PIL.Image.LANCZOS)).astype(np.float32) / 255
        pixels = torch.as_tensor(arr).permute(2, 0, 1)[None].to(self.device)
        mean, std = (torch.tensor(cfg[k], device=self.device).view(1, 3, 1, 1) for k in ("image_mean", "image_std"))
        with self.on_device(self.image_encoder) as enc:
            hidden = enc(((pixels - mean) / std).to(enc.dtype), output_hidden_states=True).hidden_states[-1]
        tokens = F.layer_norm(hidden.float(), hidden.shape[-1:])
        n = size // 16
        out = {"global": tokens[:, :-n * n], "patches": tokens[:, -n * n:].reshape(1, n, n, -1).permute(0, 3, 1, 2), "size": size}
        if upsample:
            with self.on_device(self.feature_upsampler) as naf:
                out["queries"], out["keys"] = naf.queries_and_keys(pixels, (n, n), (upsample, upsample))
        return out

    @torch.no_grad()
    def project_features(self, encoded: dict, coords: torch.Tensor, grid_resolution: int, fov: float,
                         distance: Optional[float] = None, mesh_scale: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Build the conditioning of a stage for a set of voxels: the global tokens, and for every voxel the image
        features at the pixel it projects to.

        Args:
            encoded (`dict`):
                The result of [`~Pixal3DPipeline.encode_image`].
            coords (`torch.Tensor`):
                The integer voxel coordinates `(N, 3)`.
            grid_resolution (`int`):
                The resolution of the grid the coordinates are on.
            fov (`float`):
                The horizontal field of view of the camera in radians.
            distance (`float`, *optional*):
                The distance of the camera. By default the one at which the middle slice of the cube spans the
                image.
            mesh_scale (`float`, *optional*, defaults to 1.0):
                The size of the object relative to the unit cube.

        Returns:
            `tuple`: The global tokens `(1, 5, 1024)`, and the projected features `(1, N, 1024)`, or `(1, N, 2048)`
            when `encoded` holds upsampled features.
        """
        distance = camera_distance(fov, mesh_scale) if distance is None else distance
        points = project_voxels(coords.to(self.device), grid_resolution, fov, distance, mesh_scale, encoded["size"])
        patches = encoded["patches"]
        projected = F.grid_sample(patches, points[None, :, None].to(patches.dtype), mode="bilinear", align_corners=False,
                                  padding_mode="border")[0, :, :, 0].T
        if "queries" in encoded:  # the upsampled map, evaluated only at the pixels the voxels land between
            size = encoded["queries"].shape[:2]
            pixels, weights = _bilinear(points, *size)
            unique, inverse = torch.unique(pixels.reshape(-1, 2), dim=0, return_inverse=True)
            with self.on_device(self.feature_upsampler) as naf:
                fine = naf.attend(encoded["queries"], encoded["keys"], patches, unique, size)
            fine = (fine[inverse].reshape(-1, 4, fine.shape[-1]) * weights[..., None]).sum(1)
            projected = torch.cat([projected, fine], -1)
        return encoded["global"], projected[None]

    # Copied from sculptors.pipelines.trellis2.pipeline_trellis2.Trellis2Pipeline._sample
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
        for i, t in enumerate(self.progress_bar(self.scheduler.timesteps, desc=stage)):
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

    # Copied from sculptors.pipelines.trellis2.pipeline_trellis2.Trellis2Pipeline.sample_structure with Trellis2Pipeline->Pixal3DPipeline, Trellis2Output->Pixal3DOutput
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
                The conditioning tokens of one image, from [`~Pixal3DPipeline.encode_image`].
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
        flow = self.structure_transformer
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
        coords = occupied[0, 0].nonzero().int()
        logger.info(f"structure: {coords.shape[0]:,} occupied voxels on a {resolution}^3 grid")
        return coords, latents

    # Copied from sculptors.pipelines.trellis2.pipeline_trellis2.Trellis2Pipeline._sample_latent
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
        # onto the nodes of the coarser grid, where the projected features are read
        return torch.unique(((fine + 0.5) / lr_resolution * (resolution // 16 - 1)).round().int(), dim=0)

    # Copied from sculptors.pipelines.trellis2.pipeline_trellis2.Trellis2Pipeline.sample_shape with Trellis2Pipeline->Pixal3DPipeline, Trellis2Output->Pixal3DOutput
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
                The occupied voxels `(N, 3)` from [`~Pixal3DPipeline.sample_structure`].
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
                The model of a single sampling. Defaults to `shape_transformer_512`; pass `shape_transformer_1024` with `coords`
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
        flow = self.shape_transformer_512 if flow is None or cond_hr is not None else flow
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
        logger.info(f"shape: cascade to {resolution}, {hr_coords.shape[0]:,} voxels")
        if callable(cond_hr):
            cond_hr = cond_hr(hr_coords, resolution)
        if num_inference_steps_hr is not None:
            sampling["num_inference_steps"] = num_inference_steps_hr
        if guidance_scale_hr is not None:
            sampling["guidance_scale"] = guidance_scale_hr
        high = self._sample_latent(self.shape_transformer_1024, hr_coords, cond_hr, channels, None, generator, latents_hr,
                                   callback_on_step_end, "shape_hr", **sampling)
        batch = torch.zeros(hr_coords.shape[0], 1, dtype=torch.int32, device=self.device)
        return SparseTensor(torch.cat([batch, hr_coords.int()], 1), decoder.denormalize(high), resolution // 16), resolution

    # Copied from sculptors.pipelines.trellis2.pipeline_trellis2.Trellis2Pipeline.decode_shape with Trellis2Pipeline->Pixal3DPipeline, Trellis2Output->Pixal3DOutput
    @torch.no_grad()
    def decode_shape(self, slat: SparseTensor, resolution: int) -> Tuple[Mesh, List[torch.Tensor], SparseTensor]:
        """
        Decode a shape latent to the raw mesh: the shape decoder, then the dual-grid meshing of the pipeline's
        `mesh_processor`.

        Args:
            slat ([`SparseTensor`]):
                The shape latent from [`~Pixal3DPipeline.sample_shape`].
            resolution (`int`):
                The resolution the latent decodes at, as returned with it.

        Returns:
            `tuple`: The raw [`Mesh`] in `[-0.5, 0.5]^3`; the subdivisions the decoder predicted, which the texture
            decoder follows; and the decoder's raw output as a [`SparseTensor`].
        """
        with self.on_device(self.shape_decoder) as dec:
            raw, subs = dec(slat.replace(slat.feats.to(dec.dtype)), return_dict=False)
        return self.mesh_processor.postprocess(raw, voxel_resolution=resolution, output_type="raw"), subs, raw

    # Copied from sculptors.pipelines.trellis2.pipeline_trellis2.Trellis2Pipeline.sample_texture with Trellis2Pipeline->Pixal3DPipeline, Trellis2Output->Pixal3DOutput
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
                The shape latent from [`~Pixal3DPipeline.sample_shape`].
            flow ([`Trellis2FlowTransformer`], *optional*):
                The texture model. Defaults to `texture_transformer_1024`; pass `texture_transformer_512` for a 512 shape.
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
        flow = flow or self.texture_transformer_1024
        shape = self.shape_decoder.normalize(shape_slat.feats)
        tex = self._sample_latent(
            flow, shape_slat.coords[:, 1:], cond, flow.in_channels - shape.shape[1], shape, generator, latents, callback_on_step_end,
            "texture", num_inference_steps=num_inference_steps, guidance_scale=guidance_scale, guidance_rescale=guidance_rescale,
            guidance_interval=guidance_interval, shift=shift)
        return shape_slat.replace(self.texture_decoder.denormalize(tex))

    # Copied from sculptors.pipelines.trellis2.pipeline_trellis2.Trellis2Pipeline.decode_texture with Trellis2Pipeline->Pixal3DPipeline, Trellis2Output->Pixal3DOutput
    @torch.no_grad()
    def decode_texture(self, tex_slat: SparseTensor, subs: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Decode a texture latent to PBR attributes on the surface voxels.

        Args:
            tex_slat ([`SparseTensor`]):
                The texture latent from [`~Pixal3DPipeline.sample_texture`].
            subs (`List[torch.Tensor]`):
                The subdivisions from [`~Pixal3DPipeline.decode_shape`], so that the texture lands on the voxels
                of the shape.

        Returns:
            `tuple`: The voxel coordinates `(N, 3)` and the attributes `(N, 6)` in `[0, 1]`: base colour, metallic,
            roughness and alpha.
        """
        with self.on_device(self.texture_decoder) as dec:
            out, _ = dec(tex_slat.replace(tex_slat.feats.to(dec.dtype)), guide_subs=subs, return_dict=False)
        return out.coords[:, 1:].cpu(), (out.feats.float() * 0.5 + 0.5).cpu()

    # Copied from sculptors.pipelines.trellis2.pipeline_trellis2.Trellis2Pipeline._stage_arguments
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

    # Copied from sculptors.pipelines.trellis2.pipeline_trellis2.Trellis2Pipeline._finish with Trellis2Pipeline->Pixal3DPipeline, Trellis2Output->Pixal3DOutput
    def _finish(self, out: "Pixal3DOutput", output_type: str, face_count: Optional[int], texture_size: int, return_dict: bool):
        """The result of ``__call__`` from the raw output of every image."""
        if output_type == "latent":
            out = type(out)(latents=out.latents)
        elif output_type == "mesh":  # "raw" keeps what the decoders gave; the mesh processor finishes it
            textured = bool(out.voxel_attrs)
            out = type(out)(meshes=[
                self.mesh_processor.postprocess(
                    raw, out.voxel_coords[i] if textured else None, out.voxel_attrs[i] if textured else None, out.resolutions[i],
                    output_type=output_type, face_count=face_count, texture_size=texture_size, device=self.device,
                    metadata={"pipeline": type(self).__name__})
                for i, raw in enumerate(out.raw_meshes)])
        else:
            out.latents = None
        return out if return_dict else out.to_tuple()

    # Copied from sculptors.pipelines.trellis2.pipeline_trellis2.Trellis2Pipeline._decode with Trellis2Pipeline->Pixal3DPipeline, Trellis2Output->Pixal3DOutput
    def _decode(self, out: "Pixal3DOutput", slat: SparseTensor, tex_slat: Optional[SparseTensor], resolution: int,
                output_type: str) -> None:
        """Add one image's result to ``out``: its latents, or its raw mesh and voxels."""
        if output_type == "latent":
            out.latents.append({"shape": slat, "texture": tex_slat})
            return
        with logging.log_step(logger, "decode") as note:
            mesh, subs, _ = self.decode_shape(slat, resolution)
            out.raw_meshes.append(mesh)
            out.resolutions.append(resolution)
            note["detail"] = f"raw mesh of {mesh.num_faces:,} faces"
            if tex_slat is not None:
                coords, attrs = self.decode_texture(tex_slat, subs)
                out.voxel_coords.append(coords)
                out.voxel_attrs.append(attrs)
                note["detail"] += f", {coords.shape[0]:,} PBR voxels"

    @torch.no_grad()
    def __call__(
        self,
        image,
        *,
        fov: Optional[float] = None,
        mesh_scale: float = 1.0,
        pipeline_type: str = "1536_cascade",
        num_inference_steps=None,
        guidance_scale=None,
        generator=None,
        latents=None,
        max_num_tokens: int = 49152,
        texture: bool = True,
        texture_size: int = 4096,
        output_type: str = "mesh",
        face_count: Optional[int] = None,
        return_dict: bool = True,
        callback_on_step_end: Optional[Callable] = None,
    ):
        """
        Generate a textured mesh aligned with an image.

        Args:
            image (`PIL.Image.Image`, `np.ndarray`, `torch.Tensor` or a `list` of them):
                The image or images of the object. A list is generated one image after another, all with the same
                camera. The alpha channel of an RGBA image is used as the object mask; other images get a mask from
                `background_remover` when the pipeline has one.
            fov (`float`, *optional*):
                The horizontal field of view of the camera that took the image, in radians. The model was trained
                with the true one. `None` assumes the original's default of 0.8576 radians (49 degrees). The
                original estimates the value from the image with MoGe-2, which is not ported.
            mesh_scale (`float`, *optional*, defaults to 1.0):
                The size of the object relative to the unit cube.
            pipeline_type (`str`, *optional*, defaults to `"1536_cascade"`):
                `"1536_cascade"`, the original's default, or `"1024_cascade"`.
            num_inference_steps (`int` or `Dict[str, int]`, *optional*):
                The number of denoising steps of every sampling, or a dict naming stages among `"structure"`,
                `"shape"`, `"shape_hr"` and `"texture"`. Stages that are not named keep the original's 12.
            guidance_scale (`float` or `Dict[str, float]`, *optional*):
                The classifier-free guidance scale. One number sets the structure and shape samplings, whose
                original value is 7.5, and leaves the texture sampling unguided. A dict names stages.
            generator (`torch.Generator` or `List[torch.Generator]`, *optional*):
                The source of the starting noise of every sampling. A list gives one generator per image.
            latents (`torch.Tensor` or `Dict[str, torch.Tensor]`, *optional*):
                Starting noise in place of `generator`, as a dict naming stages; a single tensor is the structure
                stage's. Only with a single image.
            max_num_tokens (`int`, *optional*, defaults to 49152):
                The token limit of the second shape sampling. See [`~Pixal3DPipeline.sample_shape`].
            texture (`bool`, *optional*, defaults to `True`):
                Whether to run the texture stage. Without it the mesh has no material.
            texture_size (`int`, *optional*, defaults to 4096):
                The side of the baked textures in pixels.
            output_type (`str`, *optional*, defaults to `"mesh"`):
                `"mesh"` returns finished meshes, `"raw"` the decoders' output, and `"latent"` the latents with
                nothing decoded.
            face_count (`int`, *optional*):
                The number of triangles of a finished mesh. `None` means 1,000,000, the target of the original's
                export.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return a [`~pipelines.pixal3d.pipeline_pixal3d.Pixal3DOutput`] or a tuple.
            callback_on_step_end (`Callable`, *optional*):
                A function called after every step of every sampling as
                `callback_on_step_end(pipe, stage, step, timestep, callback_kwargs)`, where `stage` is the name of
                the sampling, `step` its step index (restarting at 0 for each sampling) and `callback_kwargs` a dict
                with the current `latents`. It may return a dict with `latents` to replace them.

        Returns:
            [`~pipelines.pixal3d.pipeline_pixal3d.Pixal3DOutput`] or `tuple`:
            With `return_dict=True`, an output whose fields are filled according to `output_type`. Otherwise the
            tuple of its fields, `meshes` first.

        Examples:

        ```py
        >>> import math
        >>> import PIL.Image
        >>> import torch
        >>> import sculptors as sc

        >>> pipe = sc.Pipeline.from_pretrained("sculptors-community/Pixal3D", dtype="auto")
        >>> pipe.enable_model_cpu_offload("cuda")
        >>> image = PIL.Image.open("cutout.png")
        >>> mesh = pipe(image=image, fov=math.radians(40), generator=torch.Generator("cpu").manual_seed(0)).meshes[0]
        >>> sc.export_to_glb(mesh, "out.glb")
        ```
        """
        if pipeline_type not in ("1024_cascade", "1536_cascade"):
            raise ValueError(f"unknown pipeline_type {pipeline_type!r}")
        structure, shape, tex = self._stage_arguments(pipeline_type, output_type, num_inference_steps, guidance_scale, latents,
                                                      callback_on_step_end)
        fov = DEFAULT_FOV if fov is None else float(fov)
        if not 0 < fov < math.pi:
            raise ValueError("fov is the horizontal field of view in radians")
        distance = camera_distance(fov, mesh_scale)
        camera = dict(fov=fov, distance=distance, mesh_scale=mesh_scale)
        images = self.image_processor.as_list(image)
        if latents is not None and len(images) != 1:
            raise ValueError("latents are the noise of one shape: pass a single image with them")
        r = self.structure_transformer.resolution
        g = torch.arange(r)
        grid = torch.stack(torch.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
        out = Pixal3DOutput(raw_meshes=[], voxel_coords=[], voxel_attrs=[], resolutions=[], latents=[])
        for image, generator in zip(images, per_image(generator, len(images))):
            masks = self.remove_background([image])
            cond = self.project_features(self.encode_image(image, 512, masks), grid, r, **camera)
            coords, _ = self.sample_structure(cond, 32, generator=generator, **structure)

            cond = self.project_features(self.encode_image(image, 512, masks, upsample=512), coords, 32, **camera)
            hr = self.encode_image(image, 1024, masks, upsample=512)
            slat, resolution = self.sample_shape(
                cond, coords, lambda voxels, res: self.project_features(hr, voxels, res // 16, **camera),
                1024 if pipeline_type == "1024_cascade" else 1536, max_num_tokens, generator=generator, **shape)
            del cond, hr
            tex_slat = None
            if texture:
                cond = self.project_features(self.encode_image(image, 1024, masks, upsample=1024), slat.coords[:, 1:],
                                             resolution // 16, **camera)
                tex_slat = self.sample_texture(cond, slat, generator=generator, **tex)
                del cond
            self._decode(out, slat, tex_slat, resolution, output_type)
        return self._finish(out, output_type, face_count, texture_size, return_dict)
