"""IDOL: one image -> 3D Gaussians.

Port of ``IdolPipeline`` from https://github.com/speridlabs/idol-sdk (Apache-2.0). A flow transformer denoises
8,192 latent tokens and a camera token conditioned on DINOv3 ViT-H+/16 and FLUX.2 VAE tokens of the image; an
octree decoder places anchor points from the latent and a Gaussian decoder turns each anchor into 32 Gaussians.

The networks, the schedule, the guidance and the preprocessing follow the original, as do its precisions: the
transformer and decoder blocks in float16 with the rest in float32, DINOv3 and the VAE in bfloat16, BiRefNet in
float16, and on CUDA TF32 matrix products while sampling (the original's default ``optimize=True``). Its
``torch.compile`` and cuDNN attention are speed settings and are not reproduced. With a CUDA generator the random
draws are the original's: the VAE posterior, the starting noise, then the octree's resampling and jitter.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import PIL.Image
import torch
import torch.nn.functional as F

from ...utils.gaussians import Gaussians
from ...utils.torch_utils import randn_tensor
from ...schedulers import is_stock_euler
from ..outputs import ImageTo3DGSOutput
from ..pipeline_utils import ImageTo3DGSPipeline, Pipeline, per_stage
from .image_processor import has_real_alpha

Callback = Callable[["Pipeline", str, int, torch.Tensor, dict], Optional[dict]]
# The original's frame (z up, inside [-0.5, 0.5]^3) to the library's (y up, inside [-1, 1]^3, facing +z).
TO_LIBRARY_FRAME = ((1, 0, 0), (0, 0, 1), (0, -1, 0))


def decode_camera(camera: torch.Tensor) -> Dict[str, float]:
    """
    The original's ``decode_camera``: a camera token `(5,)` -> `yaw` and `pitch` (radians), `radius` and the
    vertical field of view `fov` (degrees). An inverse distance under 1e-3 is an orthographic camera (radius 1000).
    """
    direction, inverse_distance, half_width = camera[:3].float(), float(camera[3]), float(camera[4])
    norm = float(torch.norm(direction))
    dx, dy, dz = (direction / norm).tolist() if norm > 1e-6 else (0.0, 0.0, 1.0)
    if inverse_distance < 1e-3:
        radius = 1000.0
        fov = math.degrees(2 * math.atan(half_width / radius))
    else:
        radius = 1.0 / inverse_distance
        fov = math.degrees(2 * math.atan(half_width * inverse_distance))
    return {"yaw": math.atan2(dx, dy), "pitch": math.asin(float(np.clip(dz, -1.0, 1.0))), "radius": radius, "fov": fov}


@dataclass
class IdolOutput(ImageTo3DGSOutput):
    """
    Output of [`IdolPipeline`].

    Args:
        gaussians (`List[Gaussians]`, *optional*):
            With `output_type="gaussians"`: one [`Gaussians`] per image, y up, inside `[-1, 1]^3`, facing +z.
        latents (`torch.Tensor`, *optional*):
            With `output_type="latent"`: the denoised latents, of shape `(batch_size, 8192, 16)`.
        cameras (`List[Dict[str, float]]`, *optional*):
            The predicted camera of each input image: `yaw` and `pitch` in radians, `radius`, and the vertical field
            of view `fov` in degrees, in the original's frame (z up).
    """

    cameras: Optional[List[Dict[str, float]]] = None


class IdolPipeline(ImageTo3DGSPipeline):
    """
    Pipeline for image-to-3D Gaussians with IDOL.

    This pipeline inherits from [`ImageTo3DGSPipeline`]. Check [`Pipeline`] for the methods shared by all
    pipelines (loading, saving, moving between devices).

    Args:
        image_processor ([`IdolImageProcessor`]):
            Crops the object and composites it on black at 1024 pixels.
        image_encoder (`transformers.DINOv3ViTModel`):
            DINOv3 ViT-H+/16. Its layer-normalised tokens condition the transformer.
        vae ([`AutoencoderKLFlux2Encoder`]):
            The encoder of the FLUX.2 VAE. Its normalised, patchified latents are the second set of image tokens.
        transformer ([`IdolTransformer`]):
            Denoises the latent and the camera token.
        octree_decoder ([`IdolOctreeDecoder`]):
            Places the anchor points.
        gaussian_decoder ([`IdolGaussianDecoder`]):
            Turns each anchor into Gaussians.
        scheduler ([`FlowMatchEulerScheduler`]):
            The schedule, with the original's `shift` of 3. With this scheduler the steps are the original's, to the
            bit; another scheduler is stepped through.
        background_remover ([`BiRefNet`], *optional*):
            Gives images without a real alpha channel their mask.
    """

    _optional_components = ("background_remover",)
    output_types = ("gaussians", "latent")
    stages = ("sampling",)

    def __init__(self, image_processor, image_encoder, vae, transformer, octree_decoder, gaussian_decoder, scheduler,
                 background_remover=None):
        super().__init__()
        self.register_modules(image_processor=image_processor, image_encoder=image_encoder, vae=vae, transformer=transformer,
                              octree_decoder=octree_decoder, gaussian_decoder=gaussian_decoder, scheduler=scheduler,
                              background_remover=background_remover)

    def _loaded_with_dtype(self, dtype) -> None:
        if dtype == "auto" and self.background_remover is not None:
            self.background_remover.to(torch.float16)  # the original runs BiRefNet in float16

    @torch.no_grad()
    def remove_background(self, images: list) -> list:
        """
        Get the foreground mask of every image from the `background_remover` component, as the original computes it:
        the image resized to the remover's input with bilinear interpolation (corners aligned), the probabilities
        resized back the same way and truncated to uint8.

        Args:
            images (`list`):
                Images resized by [`~IdolImageProcessor.resize`], as `PIL.Image.Image`.

        Returns:
            `list`: One mask per image, a mode `"L"` image of its size, or `None` for an image whose alpha channel
            masks something (the original's rule) and for every image when the pipeline has no `background_remover`.
        """
        masks = [None] * len(images)
        if self.background_remover is None:
            return masks
        todo = [i for i, im in enumerate(images) if not has_real_alpha(im)]
        if todo:
            with self.on_device(self.background_remover) as remover:
                for i in todo:
                    masks[i] = self._predict_mask(remover, images[i])
        return masks

    def _predict_mask(self, remover, image: PIL.Image.Image) -> PIL.Image.Image:
        width, height = image.size
        x = torch.from_numpy(np.array(image.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1)[None]
        n = remover.input_size
        x = F.interpolate(x, size=(n, n), mode="bilinear", align_corners=True)
        x = (x - torch.tensor(remover.image_mean).view(1, 3, 1, 1)) / torch.tensor(remover.image_std).view(1, 3, 1, 1)
        param = next(remover.parameters())
        alpha = torch.sigmoid(remover(x.to(param.device, param.dtype), return_dict=False)[0])
        alpha = F.interpolate(alpha.float(), size=(height, width), mode="bilinear", align_corners=True)[0, 0]
        alpha = (alpha.clamp(0, 1) * 255).to(torch.uint8).cpu().numpy()
        return PIL.Image.fromarray(alpha, "L")

    def preprocess(self, image, crop_scale: Optional[float] = None) -> torch.Tensor:
        """
        The images the encoders see: resized, masked (by `background_remover` when an image has no real alpha),
        cropped and composited on black.

        Returns:
            `torch.Tensor` of shape `(batch_size, 3, 1024, 1024)`, in `[0, 1]`.
        """
        resized = [self.image_processor.resize(im) for im in self.image_processor.as_list(image)]
        masks = self.remove_background(resized)
        return self.image_processor(images=resized, masks=masks, crop_scale=crop_scale, return_tensors="pt").images

    @torch.no_grad()
    def encode_image(self, image, generator=None, crop_scale: Optional[float] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        The two sets of image tokens of one image or a batch: background removal, the processor, then the
        encoders, as the original's ``ImageEncoder``.

        Args:
            image (`PIL.Image.Image`, `np.ndarray`, `torch.Tensor` or a `list` of them):
                The image or images.
            generator (`torch.Generator`, *optional*):
                The source of the VAE posterior's noise.
            crop_scale (`float`, *optional*):
                Overrides the processor's `crop_scale`.

        Returns:
            `tuple`: The DINOv3 tokens `(batch_size, 4101, 1280)`, layer-normalised, and the FLUX.2 VAE tokens
            `(batch_size, 4101, 128)`, with five zero tokens in front so they line up with DINOv3's class and
            register tokens; both in float32.
        """
        return self._encode_pixels(self.preprocess(image, crop_scale), generator)

    def _encode_pixels(self, pixel_values: torch.Tensor, generator=None) -> Tuple[torch.Tensor, torch.Tensor]:
        """The image tokens of preprocessed images `(batch_size, 3, 1024, 1024)` in `[0, 1]`."""
        device = self.device
        images = pixel_values.to(device)
        with self.on_device(self.image_encoder) as enc:
            out = enc(pixel_values=self.image_processor.encoder_input(images, enc.dtype))
            tokens = getattr(out, "last_hidden_state", out).float()
            tokens = F.layer_norm(tokens, tokens.shape[-1:])
        with self.on_device(self.vae) as vae:
            latents = vae(images.to(vae.dtype) * 2 - 1, generator, return_dict=False)[0]
            vae_tokens = latents.float().flatten(2).transpose(1, 2).contiguous()
        padding = torch.zeros(vae_tokens.shape[0], tokens.shape[1] - vae_tokens.shape[1], vae_tokens.shape[2], device=device)
        return tokens, torch.cat([padding, vae_tokens], dim=1)

    @torch.no_grad()
    def decode_latents(self, latents: torch.Tensor, num_gaussians: int = 262144, generator=None,
                       level: int = 8) -> List[Gaussians]:
        """
        Decode latents to Gaussians: `num_gaussians / 32` anchors from the octree decoder, 32 Gaussians from each.

        Returns:
            `List[Gaussians]`: One per latent, in the library's frame (y up, inside `[-1, 1]^3`), on the CPU.
        """
        with self.on_device(self.octree_decoder) as octree:
            per_anchor = self.gaussian_decoder.rep["num_gaussians"]
            anchors = octree.sample(latents.to(octree.device), max(1, int(num_gaussians) // per_anchor), level, generator)
        with self.on_device(self.gaussian_decoder) as decoder:
            raw = decoder.to_gaussians(anchors, decoder(anchors, latents.to(decoder.device), return_dict=False)[0])
        return [Gaussians(**{k: v.cpu() for k, v in g.items()}).transform(TO_LIBRARY_FRAME, scale=2.0) for g in raw]

    def prepare_latents(self, batch_size: int, device, generator=None, latents: Optional[torch.Tensor] = None,
                        camera_latents: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        The starting noise of the latent and of the camera token, each given or drawn from `generator` (the latent
        first, as the original draws them).

        Returns:
            `tuple`: The latent `(batch_size, 8192, 16)` and the camera token `(batch_size, 1, 5)`, in float32.
        """
        model = self.transformer
        if latents is None:
            latents = randn_tensor((batch_size, *model.latent_shape), generator, device, torch.float32)
        if camera_latents is None:
            camera_latents = randn_tensor((batch_size, 1, model.config["cam_channels"]), generator, device, torch.float32)
        return latents.to(device, torch.float32), camera_latents.to(device, torch.float32)

    @staticmethod
    def _schedule(steps: int, shift: float) -> np.ndarray:
        """The original's time grid: `linspace(1, 0, steps + 1)` shifted towards 1, in float64."""
        t = np.linspace(1, 0, steps + 1)
        return shift * t / (1 + (shift - 1) * t)

    @torch.no_grad()
    def __call__(
        self,
        image,
        *,
        num_inference_steps=None,
        guidance_scale=None,
        generator=None,
        latents: Optional[torch.Tensor] = None,
        camera_latents: Optional[torch.Tensor] = None,
        crop_scale: Optional[float] = None,
        output_type: str = "gaussians",
        num_gaussians: Optional[int] = None,
        return_dict: bool = True,
        callback_on_step_end: Optional[Callback] = None,
    ):
        """
        Generate 3D Gaussians from an image.

        Args:
            image (`PIL.Image.Image`, `np.ndarray`, `torch.Tensor` or a `list` of them):
                The image or images of the object. A list is generated as one batch. An RGBA image whose alpha
                masks something is used as it is; other images get a mask from `background_remover`.
            num_inference_steps (`int` or `Dict[str, int]`, *optional*):
                `None` means 50, the original's. The number of Euler steps.
            guidance_scale (`float` or `Dict[str, float]`, *optional*):
                `None` means 4.0, the original's. The classifier-free guidance scale `s`: `s * cond - (s - 1) * uncond`, with all-zero image tokens as
                the unconditional input. The original's `cfg_strength` is `s - 1` (3.0). Off at 1 and below.
            generator (`torch.Generator` or `List[torch.Generator]`, *optional*):
                The source of all randomness: the VAE posterior, the starting noise, the anchors. A CUDA generator
                seeded with `seed` gives the original's draws for `seed` (one image).
            latents (`torch.Tensor` or `Dict[str, torch.Tensor]`, *optional*):
                Starting noise of the latent, `(batch_size, 8192, 16)`, used in place of drawing it, or a dict naming
                the stage (`{"sampling": noise}`).
            camera_latents (`torch.Tensor`, *optional*):
                Starting noise of the camera token, `(batch_size, 1, 5)`.
            crop_scale (`float`, *optional*):
                The crop around the object over its larger side: 1.2 (the default) for renders and generated
                images, 1.7 for photos, the original's `mode="synthetic"` and `mode="real"`.
            output_type (`str`, *optional*, defaults to `"gaussians"`):
                `"gaussians"` or `"latent"`.
            num_gaussians (`int`, *optional*):
                The Gaussians per object, rounded down to a multiple of 32; 262,144 by default (the original allows
                32,768 to 1,048,576).
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return an [`~pipelines.idol.pipeline_idol.IdolOutput`] or a tuple.
            callback_on_step_end (`Callable`, *optional*):
                Called after every step as `callback_on_step_end(pipe, "sampling", step, timestep, {"latents": ...,
                "camera_latents": ...})`; it may return a dict replacing either.

        Returns:
            [`~pipelines.idol.pipeline_idol.IdolOutput`] or `tuple`: With `return_dict=False`, the tuple
            `(gaussians, latents, cameras)`.

        Examples:

        ```py
        >>> import torch
        >>> import sculptors as sc

        >>> pipe = sc.Pipeline.from_pretrained("sculptors-community/IDOL").to("cuda")
        >>> out = pipe(sc.load_image("object.png"), generator=torch.Generator("cuda").manual_seed(42))
        >>> sc.export_to_ply(out.gaussians[0], "object.ply")
        >>> out.cameras[0]  # the predicted view of the input
        ```
        """
        self._interrupt = False
        if output_type not in self.output_types:
            raise ValueError(f"unknown output_type {output_type!r}")
        if isinstance(latents, dict):
            latents = per_stage(latents, self.stages, "latents").get("sampling")
        steps = per_stage(num_inference_steps, self.stages, "num_inference_steps").get("sampling", 50)
        scale = float(per_stage(guidance_scale, self.stages, "guidance_scale").get("sampling", 4.0))
        num_gaussians = 262144 if num_gaussians is None else int(num_gaussians)
        device = self.device
        pixels = self.preprocess(image, crop_scale)
        gen = generator[0] if isinstance(generator, (list, tuple)) and len(generator) == 1 else generator
        if isinstance(gen, (list, tuple)):  # one generator per image: each image is encoded with its own
            tokens = [self._encode_pixels(pixels[i:i + 1], g) for i, g in enumerate(gen)]
            image_tokens, vae_tokens = (torch.cat(parts) for parts in zip(*tokens))
        else:
            image_tokens, vae_tokens = self._encode_pixels(pixels, gen)
        batch = image_tokens.shape[0]
        model = self.transformer
        x, cam = self.prepare_latents(batch, device, generator, latents, camera_latents)

        guided = scale > 1
        if guided:  # conditional first, then all-zero image tokens, in one batch as the original on CUDA
            image_tokens = torch.cat([image_tokens, torch.zeros_like(image_tokens)])
            vae_tokens = torch.cat([vae_tokens, torch.zeros_like(vae_tokens)])
        # With the stock scheduler the steps are the original's: its float64 time grid and x - v * (t - t_next) with
        # Python floats. Any other scheduler is stepped through; the latent and the camera token are stepped together,
        # since a scheduler advances its position at every step.
        exact = is_stock_euler(self.scheduler) and self.scheduler.config["timestep_scale"] == 1000
        if exact:
            times = self._schedule(steps, self.scheduler.config["shift"])
            timesteps = torch.tensor([1000 * t for t in times[:-1]], device=device, dtype=torch.float32)
        else:
            self.scheduler.set_timesteps(steps, device=device)
            timesteps = self.scheduler.timesteps
        tf32 = torch.backends.cuda.matmul.allow_tf32
        with self.on_device(model) as model, contextlib.ExitStack() as stack:
            if device.type == "cuda":  # the original's sampling settings on CUDA
                torch.backends.cuda.matmul.allow_tf32 = True
                stack.callback(setattr, torch.backends.cuda.matmul, "allow_tf32", tf32)
            for i, t in enumerate(self.progress_bar(timesteps, desc="sampling")):
                if self.interrupt:  # set by a callback: stop sampling
                    break
                n = 2 if guided else 1
                if exact:
                    timestep = torch.tensor([1000 * times[i]] * (n * batch), device=device, dtype=torch.float32)
                else:
                    timestep = t.expand(n * batch).to(torch.float32)
                v, v_cam = model(torch.cat([x] * n), torch.cat([cam] * n), timestep, image_tokens, vae_tokens, return_dict=False)
                if guided:
                    v = scale * v[:batch] - (scale - 1) * v[batch:]
                    v_cam = scale * v_cam[:batch] - (scale - 1) * v_cam[batch:]
                if exact:
                    x = x - v * (times[i] - times[i + 1])
                    cam = cam - v_cam * (times[i] - times[i + 1])
                else:
                    both = self.scheduler.step(torch.cat([v.flatten(1), v_cam.flatten(1)], 1), t,
                                               torch.cat([x.flatten(1), cam.flatten(1)], 1)).prev_sample
                    x, cam = both[:, :x[0].numel()].view_as(x), both[:, x[0].numel():].view_as(cam)
                if callback_on_step_end is not None:
                    out = callback_on_step_end(self, "sampling", i, t, {"latents": x, "camera_latents": cam}) or {}
                    x, cam = out.get("latents", x), out.get("camera_latents", cam)
        cameras = [decode_camera(c[0]) for c in cam]
        if output_type == "latent":
            out = IdolOutput(latents=x, cameras=cameras)
            return out if return_dict else out.to_tuple()

        gaussians = []
        for b in range(batch):
            g = gen[b] if isinstance(gen, (list, tuple)) else gen
            gaussians += self.decode_latents(x[b:b + 1], num_gaussians, g)
        for g in gaussians:
            g.metadata = self.provenance(num_inference_steps=steps, guidance_scale=scale)
        out = IdolOutput(gaussians=gaussians, cameras=cameras)
        return out if return_dict else out.to_tuple()
