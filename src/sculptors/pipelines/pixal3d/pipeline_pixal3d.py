"""Pixal3D: image -> mesh with PBR attributes, with image features aligned to the voxels.

Port of ``Pixal3DImageTo3DPipeline`` and ``inference.py`` from https://github.com/TencentARC/Pixal3D (MIT).
It is TRELLIS.2 (same decoders, same schedulers, same three stages) with one change to the conditioning: every
voxel token also receives the image features found where that voxel lands in the picture, for a pinhole
camera in front of the object. From the second stage on these are DINOv3 patch features concatenated with
the same features upsampled by NAF. The generated shape therefore lines up with the input image.
"""

from __future__ import annotations

import math
from typing import Callable, Optional, Tuple

import numpy as np
import PIL.Image
import torch
import torch.nn.functional as F

from ..pipeline_utils import per_image
from ..trellis2.pipeline_trellis2 import Trellis2Output, Trellis2Pipeline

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


class Pixal3DOutput(Trellis2Output):
    """
    Output of [`Pixal3DPipeline`]. It has the fields and the `postprocess` method of
    [`~pipelines.trellis2.pipeline_trellis2.Trellis2Output`].

    The model's own frame, in which `raw_meshes` are given, has the image's right as +x, its up as +y and the
    camera on +z.
    """

    _pipeline_name = "Pixal3DPipeline"

    @staticmethod
    def _to_gltf_frame(v: torch.Tensor) -> torch.Tensor:
        # the original exports through TRELLIS.2's z-up conversion and then turns the result: together, half a
        # turn about the vertical axis
        return torch.stack([-v[:, 0], v[:, 1], -v[:, 2]], 1)


class Pixal3DPipeline(Trellis2Pipeline):
    """
    Pipeline for image-to-3D generation with Pixal3D. It generates a mesh with PBR textures whose shape lines
    up with the input image.

    Pixal3D is TRELLIS.2 with one change to the conditioning: every voxel token also receives the image
    features found where that voxel lands in the picture, for a pinhole camera in front of the object. From the
    shape stage on, these are DINOv3 patch features concatenated with the same features upsampled by NAF.

    This pipeline inherits from [`Trellis2Pipeline`] and takes its components, without `texture_flow_512`, plus
    one more:

    Args:
        feature_upsampler ([`NAFUpsampler`]):
            Upsamples the image encoder's patch features, guided by the image.
    """

    component_names = Trellis2Pipeline.component_names + ("feature_upsampler",)

    def __init__(self, processor, image_encoder, structure_flow, structure_decoder, scheduler, feature_upsampler, shape_flow_512=None,
                 shape_flow_1024=None, shape_decoder=None, texture_flow_512=None, texture_flow_1024=None, texture_decoder=None,
                 background_remover=None):
        self.register_components(
            processor=processor, image_encoder=image_encoder, structure_flow=structure_flow, structure_decoder=structure_decoder,
            shape_flow_512=shape_flow_512, shape_flow_1024=shape_flow_1024, shape_decoder=shape_decoder,
            texture_flow_512=texture_flow_512, texture_flow_1024=texture_flow_1024, texture_decoder=texture_decoder,
            scheduler=scheduler, background_remover=background_remover, feature_upsampler=feature_upsampler)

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
        images = self.processor.as_list(image)
        if len(images) != 1:
            raise ValueError("Pixal3D conditions on a single image")
        mask = (self.remove_background(images) if masks is None else masks)[0]
        cfg = self.processor.config
        arr = np.asarray(self.processor.prepare(images[0], mask).resize((size, size), PIL.Image.LANCZOS)).astype(np.float32) / 255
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

    @staticmethod
    def _coarsen(fine: torch.Tensor, lr_resolution: int, resolution: int) -> torch.Tensor:
        # onto the nodes of the coarser grid, where the projected features are read
        return torch.unique(((fine + 0.5) / lr_resolution * (resolution // 16 - 1)).round().int(), dim=0)

    output_types = ("mesh", "raw", "latent")
    stages = ("structure", "shape", "shape_hr", "texture")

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
        texture_size: int = 2048,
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
                The token limit of the second shape sampling. See [`Trellis2Pipeline.sample_shape`].
            texture (`bool`, *optional*, defaults to `True`):
                Whether to run the texture stage. Without it the mesh has no material.
            texture_size (`int`, *optional*, defaults to 2048):
                The side of the baked textures in pixels.
            output_type (`str`, *optional*, defaults to `"mesh"`):
                `"mesh"` returns finished meshes, `"raw"` the decoders' output, and `"latent"` the latents with
                nothing decoded.
            face_count (`int`, *optional*):
                The number of triangles of a finished mesh. `None` means 200,000.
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

        >>> pipe = sc.Pipeline.from_pretrained("TencentARC/Pixal3D", dtype="auto")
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
        images = self.processor.as_list(image)
        if latents is not None and len(images) != 1:
            raise ValueError("latents are the noise of one shape: pass a single image with them")
        r = self.structure_flow.resolution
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
