"""Helpers for tests and demos: dummy models and pipelines with random weights, and analytic shapes.

Nothing here is a supported model. The SparseFlow classes exist so that loading, saving, serving and each
task's call contract can be tested without downloading weights."""

from __future__ import annotations

import torch

from ..geom.extract import extract_surface
from ..utils.mesh import Mesh
from ..utils.sdf import SDFGrid
from .image_encoder_patch import PatchImageEncoder
from .matting_patch import PatchMattingModel
from .pipeline_remesh import RemeshPipeline
from .pipeline_sparseflow import SparseFlowPipeline, SparseFlowShapePipeline, SparseFlowTexturePipeline
from .transformer_sparseflow import SparseFlowTransformer, StructureFlowTransformer
from .vae_sparseflow import SparsePBRDecoder, SparseSDFVAE


def tiny_sparseflow_pipeline(seed: int = 0, background_remover: bool = False):
    """A complete ``SparseFlowPipeline`` with tiny random weights (about 1M parameters).

    Its outputs are noise-shaped: use it to test loading, saving, serving and
    the stage plumbing, not to judge quality. ``background_remover=True`` adds
    the optional matting component (also random).
    """
    from ..image_processor import ImageProcessor
    from ..schedulers import FlowMatchEulerScheduler

    torch.manual_seed(seed)
    dim = 48
    pipe = SparseFlowPipeline(
        processor=ImageProcessor(size=32),
        image_encoder=PatchImageEncoder(image_size=32, patch_size=8, dim=dim, depth=1, num_heads=4),
        structure_flow=StructureFlowTransformer(resolution=6, dim=dim, context_dim=dim, depth=1, num_heads=4),
        latent_flow=SparseFlowTransformer(in_channels=4, dim=dim, context_dim=dim, depth=1, num_heads=4),
        shape_vae=SparseSDFVAE(latent_channels=4, channels=16, num_levels=2),
        texture_flow=SparseFlowTransformer(in_channels=4, dim=dim, context_dim=dim, depth=1, num_heads=4,
                                           attn_mode="windowed", window_size=4),
        texture_decoder=SparsePBRDecoder(latent_channels=4, channels=16, num_blocks=1),
        scheduler=FlowMatchEulerScheduler(),
        background_remover=PatchMattingModel(input_size=32, channels=8, depth=2) if background_remover else None,
    )
    for m in pipe._modules():
        m.eval()
    return pipe


def sphere_sdf(resolution: int = 48, radius: float = 0.35) -> SDFGrid:
    g = torch.linspace(-0.5, 0.5, resolution)
    xyz = torch.stack(torch.meshgrid(g, g, g, indexing="ij"), -1)
    return SDFGrid(xyz.norm(dim=-1) - radius, resolution, torch.tensor([[-0.5] * 3, [0.5] * 3]))


def sphere_mesh(resolution: int = 48, radius: float = 0.35) -> Mesh:
    return extract_surface(sphere_sdf(resolution, radius))


def torus_mesh(resolution: int = 64, major: float = 0.3, minor: float = 0.1) -> Mesh:
    g = torch.linspace(-0.5, 0.5, resolution)
    x, y, z = torch.meshgrid(g, g, g, indexing="ij")
    sdf = torch.sqrt((torch.sqrt(x**2 + z**2) - major) ** 2 + y**2) - minor
    return extract_surface(SDFGrid(sdf, resolution, torch.tensor([[-0.5] * 3, [0.5] * 3])))
