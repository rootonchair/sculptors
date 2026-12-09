"""TriFlow: a mesh -> a compact mesh with artist-like triangle topology, through a nearest-vertex vector field.

Port of the inference of https://github.com/DerKleineLi/triflow (``inference.py``). The input is scaled into a
512^3 grid. The SDF VAE encodes the band of its signed distance field to a latent on a 64^3 grid; a flow
transformer conditioned on that latent, a target face count and a target quad ratio samples the latent of a
nearest-vertex vector field (NVF) on the voxels the surface passes through; the NVF VAE decodes it on those voxels.
The mesh processor turns the field into a mesh by watershed clustering and constrained quadric edge collapse.

The weights are released under the Automotive Development Public Non-Commercial License (ADPNCL) v1.0.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Callable, List, Optional, Union

import numpy as np
import torch

from ...geom.topology import topology_report
from ...schedulers import is_stock_euler
from ...sparse import ops as sparse_ops
from ...sparse.tensor import SparseTensor
from ...utils import logging
from ...utils.mesh import Mesh
from ...utils.torch_utils import randn_tensor
from ..outputs import MeshOutput
from ..pipeline_utils import MeshToMeshPipeline, per_image, per_stage
from .mesh_processor import TriFlowMeshProcessor, TriFlowShape

logger = logging.get_logger(__name__)


@dataclass
class TriFlowOutput(MeshOutput):
    """
    Output of [`TriFlowPipeline`].

    Args:
        meshes (`List[Mesh]`, *optional*):
            With `output_type="mesh"`: one [`Mesh`] per input, at its scale and position.
        reports (`List[Dict[str, Any]]`, *optional*):
            With `output_type="mesh"`: per mesh, the achieved `face_count`, the `target_face_count` and the topology
            checks of `sculptors.geom.topology_report`.
        fields (`List[SparseTensor]`, *optional*):
            With `output_type="field"`: per mesh, the decoded nearest-vertex field on the voxels of the 512^3 grid
            its surface passes through: the offset to the nearest vertex, in units of the grid's side.
        latents (`List[SparseTensor]`, *optional*):
            With `output_type="latent"`: per mesh, the sampled latent of the field on the 64^3 grid.
    """

    fields: Optional[List[SparseTensor]] = None
    latents: Optional[List[SparseTensor]] = None


class TriFlowPipeline(MeshToMeshPipeline):
    """
    Pipeline for retopology with TriFlow: it rebuilds a mesh with a compact, artist-like triangle topology whose
    triangles pair into quads, close to a target face count.

    This pipeline inherits from [`MeshToMeshPipeline`]. Check [`Pipeline`] for the methods shared by all pipelines
    (loading, saving, moving between devices).

    Args:
        sdf_vae ([`Direct3DS2SparseVAE`]):
            Encodes the signed distance band of the input to the latent the transformer is conditioned on.
        nvf_vae ([`Direct3DS2SparseVAE`]):
            Decodes the sampled latent to the nearest-vertex field on the input's surface voxels.
        transformer ([`TriFlowTransformer`]):
            The flow transformer that samples the latent of the field.
        scheduler ([`FlowMatchEulerScheduler`]):
            The scheduler used with `transformer`.

    Precision: as the original's `inference.py`, the networks keep float32 weights and run under float16
    autocast; `autocast_dtype` holds that dtype. `from_pretrained(dtype="auto")`, the default, keeps it;
    `from_pretrained(dtype=torch.float32)` runs in float32 (`autocast_dtype = None`). It can also be set directly.
    """

    output_types = ("mesh", "field", "latent")
    stages = ("field",)

    def __init__(self, sdf_vae, nvf_vae, transformer, scheduler):
        super().__init__()
        self.register_modules(sdf_vae=sdf_vae, nvf_vae=nvf_vae, transformer=transformer, scheduler=scheduler)
        # preprocessing and reconstruction, built here, not loaded: its grids are the models' (64 latent voxels per
        # side, 512 fine ones for the released weights)
        latent = transformer.config.resolution
        self.mesh_processor = TriFlowMeshProcessor(resolution=latent * nvf_vae.upsampling_factor, latent_resolution=latent)
        self.autocast_dtype: Optional[torch.dtype] = torch.float16  # the original's mixed precision

    def _loaded_with_dtype(self, dtype) -> None:
        # "auto": the original's float16 autocast; a half-precision dtype runs under autocast to it; float32 without
        if dtype == "auto":
            self.autocast_dtype = torch.float16
        else:
            dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
            self.autocast_dtype = dtype if dtype in (torch.float16, torch.bfloat16) else None

    def _autocast(self):
        """The precision the networks run in: autocast to `autocast_dtype`, or nothing when it is `None`."""
        if self.autocast_dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(self.device.type, dtype=self.autocast_dtype)

    @torch.no_grad()
    def encode_shape(self, sdf: SparseTensor) -> SparseTensor:
        """
        Encode signed distance bands with the SDF VAE.

        Args:
            sdf ([`SparseTensor`]):
                The bands, as [`TriFlowMeshProcessor.preprocess`] returns them.

        Returns:
            [`SparseTensor`]: The mean of the posterior on the 64^3 grid.
        """
        with self.on_device(self.sdf_vae) as vae, self._autocast():
            latents = vae.encode(sdf.to(self.device)).latents
        return latents.replace(latents.feats.float())

    def prepare_latents(self, num_voxels: int, device, generator=None, latents: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        The starting noise of the field latent: `latents` when given, else drawn from `generator`.

        Returns:
            `torch.Tensor` of shape `(num_voxels, in_channels)`, one row per latent voxel, in float32.
        """
        channels = self.transformer.config.in_channels
        if latents is None:
            latents = randn_tensor((num_voxels, channels), generator, device, torch.float32)
        elif latents.shape != (num_voxels, channels):
            raise ValueError(f"latents must have shape {(num_voxels, channels)}, one row per latent voxel")
        return latents.to(device, torch.float32)

    @torch.no_grad()
    def sample_field_latent(self, shape_latents: SparseTensor, voxel_coords: torch.Tensor, face_count: torch.Tensor,
                            quad_ratio: torch.Tensor, num_inference_steps: int = 50, generator: Optional[torch.Generator] = None,
                            latents: Optional[torch.Tensor] = None, callback_on_step_end: Optional[Callable] = None) -> SparseTensor:
        """
        Sample the latent of the nearest-vertex field of one mesh.

        Args:
            shape_latents ([`SparseTensor`]):
                The SDF latent of the mesh, from [`~TriFlowPipeline.encode_shape`], as batch item 0.
            voxel_coords (`torch.Tensor` of shape `(num_voxels, 3)`):
                The surface voxels of the 512^3 grid. The latent lives on the 64^3 voxels that contain them.
            face_count (`torch.Tensor` of shape `(1,)`):
                The target face count.
            quad_ratio (`torch.Tensor` of shape `(1,)`):
                The target quad ratio.
            num_inference_steps (`int`, *optional*, defaults to 50):
                The number of denoising steps, the original's.
            generator (`torch.Generator`, *optional*):
                The source of the starting noise.
            latents (`torch.Tensor`, *optional*):
                Starting noise of shape `(num_latent_voxels, 16)`, one row per latent voxel in the order of their
                coordinates, used in place of `generator`.
            callback_on_step_end (`Callable`, *optional*):
                Called after every step as `callback_on_step_end(pipe, "field", step, timestep, {"latents": ...})`.

        Returns:
            [`SparseTensor`]: The sampled latent.
        """
        flow = self.transformer
        device = self.device
        factor = self.nvf_vae.upsampling_factor
        coords = torch.cat([torch.zeros(len(voxel_coords), 1, dtype=torch.int32), voxel_coords.int().cpu()], 1)
        coords = sparse_ops.downsample_coords(coords, factor)[0].to(device)
        x = SparseTensor(coords, self.prepare_latents(len(coords), device, generator, latents), flow.config.resolution, 1)
        shape_latents, face_count, quad_ratio = shape_latents.to(device), face_count.to(device), quad_ratio.to(device)
        self.scheduler.set_timesteps(num_inference_steps, device=device)
        # TRELLIS's Euler sampler, on its float64 schedule, as the original calls it
        sigmas = np.linspace(1, 0, num_inference_steps + 1).tolist()
        exact = is_stock_euler(self.scheduler, shift=1.0)
        with self.on_device(flow) as model:
            for i, t in enumerate(self.progress_bar(self.scheduler.timesteps, desc="field")):
                if self.interrupt:  # set by a callback: stop sampling
                    break
                if exact:
                    t = torch.tensor([1000 * sigmas[i]], device=device, dtype=torch.float32)
                with self._autocast():
                    pred = model(x, t.reshape(-1), shape_latents, face_count, quad_ratio, return_dict=False)[0].feats.float()
                values = x.feats - (sigmas[i] - sigmas[i + 1]) * pred if exact else self.scheduler.step(pred, t, x.feats).prev_sample
                x = x.replace(values)
                if callback_on_step_end is not None:
                    x = (callback_on_step_end(self, "field", i, t.reshape(()), {"latents": x}) or {}).get("latents", x)
        return x

    @torch.no_grad()
    def decode_latents(self, latents: SparseTensor, voxel_coords: torch.Tensor) -> SparseTensor:
        """
        Decode the latent of a field on the surface voxels.

        Args:
            latents ([`SparseTensor`]):
                The sampled latent.
            voxel_coords (`torch.Tensor` of shape `(num_voxels, 4)`):
                The surface voxels, as `[batch, x, y, z]` rows.

        Returns:
            [`SparseTensor`]: On `voxel_coords`, the offset from each voxel's centre to its nearest vertex, in units
            of the grid's side.
        """
        with self.on_device(self.nvf_vae) as vae, self._autocast():
            decoded = vae.decode(latents.to(self.device), voxel_coords.to(self.device)).sample
        feats = decoded.feats.float()
        direction = torch.nn.functional.normalize(feats[:, :3], dim=-1)
        length = feats[:, 3:4] ** 2  # the VAE works on the square root of the length
        return decoded.replace(direction * (length + 1e-8))

    @torch.no_grad()
    def __call__(
        self,
        mesh: Union[Mesh, List[Mesh]],
        *,
        face_count: Optional[int] = None,
        quad_ratio: float = 0.95,
        num_inference_steps: Optional[int] = None,
        generator: Union[torch.Generator, List[torch.Generator], None] = None,
        latents: Optional[torch.Tensor] = None,
        output_type: str = "mesh",
        return_dict: bool = True,
        callback_on_step_end: Optional[Callable] = None,
    ):
        """
        Rebuild one or several meshes with TriFlow's topology.

        Args:
            mesh ([`Mesh`] or `List[Mesh]`):
                The mesh or meshes, closed or not. A list is processed one mesh after another.
            face_count (`int`, *optional*):
                The target number of triangles. It conditions the model and bounds the final simplification, which
                can stop above it. `None` means 4000, the original's default.
            quad_ratio (`float`, *optional*, defaults to 0.95):
                The target share of triangles that pair into quads, in `[0, 1]`, as the original's default.
            num_inference_steps (`int`, *optional*):
                The number of denoising steps. `None` means 50, the original's.
            generator (`torch.Generator` or `List[torch.Generator]`, *optional*):
                The source of the starting noise. A list gives one generator per mesh.
            latents (`torch.Tensor` or `Dict[str, torch.Tensor]`, *optional*):
                Starting noise in place of `generator`, see [`~TriFlowPipeline.sample_field_latent`], or a dict
                naming the stage (`{"field": noise}`). Only with a single mesh.
            output_type (`str`, *optional*, defaults to `"mesh"`):
                `"mesh"` returns meshes, `"field"` the decoded fields and `"latent"` the sampled latents.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return a [`~pipelines.triflow.pipeline_triflow.TriFlowOutput`] or a tuple.
            callback_on_step_end (`Callable`, *optional*):
                A function called after every denoising step as
                `callback_on_step_end(pipe, "field", step, timestep, callback_kwargs)`; `callback_kwargs` holds the
                current `latents`. It may return a dict with `latents` to replace them.

        Returns:
            [`~pipelines.triflow.pipeline_triflow.TriFlowOutput`] or `tuple`: With `return_dict=True`, an output
            whose fields are filled according to `output_type`. Otherwise the tuple of its fields, `meshes` first.

        Examples:

        ```py
        >>> import sculptors as sc

        >>> pipe = sc.Pipeline.from_pretrained("sculptors-community/TriFlow").to("cuda")
        >>> mesh = pipe(sc.load_mesh("scan.obj"), face_count=4000).meshes[0]
        >>> sc.export_to_obj(mesh, "retopo.obj")
        ```
        """
        self._interrupt = False
        if output_type not in self.output_types:
            raise ValueError(f"unknown output_type {output_type!r}")
        meshes = [mesh] if isinstance(mesh, Mesh) else list(mesh)
        if isinstance(latents, dict):
            latents = per_stage(latents, self.stages, "latents").get("field")
        if latents is not None and len(meshes) != 1:
            raise ValueError("latents are the noise of one mesh: pass a single mesh with them")
        face_count = 4000 if face_count is None else int(face_count)
        steps = per_stage(num_inference_steps, self.stages, "num_inference_steps").get("field", 50)
        out = TriFlowOutput(meshes=[], reports=[], fields=[], latents=[])
        for item, gen in zip(meshes, per_image(generator, len(meshes))):
            inputs = self.mesh_processor.preprocess(item)
            shape: TriFlowShape = inputs.shapes[0]
            shape_latents = self.encode_shape(inputs.sdf)
            z = self.sample_field_latent(shape_latents, shape.voxel_coords, torch.tensor([float(face_count)]),
                                         torch.tensor([float(quad_ratio)]), steps, gen, latents, callback_on_step_end)
            if output_type == "latent":
                out.latents.append(z)
                continue
            field = self.decode_latents(z, inputs.voxel_coords)
            if output_type == "field":
                out.fields.append(field.to("cpu"))
                continue
            result = self.mesh_processor.postprocess(field.to("cpu"), shape, face_count)
            result.metadata.update(self.provenance(face_count=face_count, quad_ratio=quad_ratio))
            out.meshes.append(result)
            out.reports.append({"face_count": result.num_faces, "target_face_count": face_count, **topology_report(result)})
        if output_type == "latent":
            out = TriFlowOutput(latents=out.latents)
        elif output_type == "field":
            out = TriFlowOutput(fields=out.fields)
        else:
            out = TriFlowOutput(meshes=out.meshes, reports=out.reports)
        return out if return_dict else out.to_tuple()
