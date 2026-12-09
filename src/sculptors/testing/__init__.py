"""Helpers for tests and demos: dummy models and pipelines with random weights, and analytic shapes.

Nothing here is a supported model. The SparseFlow classes exist so that loading, saving, serving and each
task's call contract can be tested without downloading weights."""

from __future__ import annotations

import io
import logging as _logging

import torch

from ..geom.extract import extract_surface
from ..utils.mesh import Mesh
from ..utils.sdf import SDFGrid
from .image_encoder_patch import PatchImageEncoder
from .matting_patch import PatchMattingModel
from .pipeline_remesh import RemeshPipeline
from .text_encoder_hash import HashTextEncoder, HashTokenizer
from .pipeline_sparseflow import SparseFlowPipeline, SparseFlowShapePipeline, SparseFlowTexturePipeline
from .transformer_sparseflow import SparseFlowTransformer, StructureFlowTransformer
from .vae_sparseflow import SparsePBRDecoder, SparseSDFVAE

# The device the shared tests run on, as diffusers' ``torch_device``: the CPU unless SCULPTORS_TEST_DEVICE names
# another ("cuda", "mps").
torch_device = __import__("os").environ.get("SCULPTORS_TEST_DEVICE", "cpu")


class CaptureLogger:
    """Collect what the library logs inside a ``with`` block, as ``diffusers.utils.testing_utils.CaptureLogger`` does.

    The library's logger does not pass its records on to the root logger, so pytest's ``caplog`` does not see them.
    ``out`` holds the text; the level is lowered to ``level`` for the block and restored after it."""

    def __init__(self, level: int = _logging.WARNING):
        from ..utils import logging

        self.logger, self.level, self.out = logging.get_logger(), level, ""
        self._stream = io.StringIO()
        self._handler = _logging.StreamHandler(self._stream)

    def __enter__(self):
        self._previous = self.logger.level
        self.logger.setLevel(min(self.level, self._previous))
        self.logger.addHandler(self._handler)
        return self

    def __exit__(self, *exc):
        self.logger.removeHandler(self._handler)
        self.logger.setLevel(self._previous)
        self.out = self._stream.getvalue()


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
        image_processor=ImageProcessor(size=32),
        image_encoder=PatchImageEncoder(image_size=32, patch_size=8, dim=dim, depth=1, num_heads=4),
        structure_transformer=StructureFlowTransformer(resolution=6, dim=dim, context_dim=dim, depth=1, num_heads=4),
        latent_transformer=SparseFlowTransformer(in_channels=4, dim=dim, context_dim=dim, depth=1, num_heads=4),
        shape_vae=SparseSDFVAE(latent_channels=4, channels=16, num_levels=2),
        texture_transformer=SparseFlowTransformer(in_channels=4, dim=dim, context_dim=dim, depth=1, num_heads=4,
                                           attn_mode="windowed", window_size=4),
        texture_decoder=SparsePBRDecoder(latent_channels=4, channels=16, num_blocks=1),
        scheduler=FlowMatchEulerScheduler(),
        background_remover=PatchMattingModel(input_size=32, channels=8, depth=2) if background_remover else None,
    )
    for m in pipe._modules():
        m.eval()
    return pipe


def tiny_trellis_text_pipeline(seed: int = 0):
    """A complete ``TrellisTextTo3DPipeline`` with tiny random weights and stand-in text components.

    Its meshes are noise-shaped: use it to test loading, saving and the call, not to judge quality."""
    from ..models import Trellis2StructureDecoder, TrellisLatentFlowTransformer, TrellisMeshDecoder, TrellisStructureFlowTransformer
    from ..pipelines import TrellisTextTo3DPipeline
    from ..schedulers import FlowMatchEulerScheduler

    torch.manual_seed(seed)
    dim = 16
    flow = dict(model_channels=48, cond_channels=dim, num_blocks=1, num_heads=4)
    pipe = TrellisTextTo3DPipeline(
        tokenizer=HashTokenizer(),
        text_encoder=HashTextEncoder(dim=dim),
        structure_transformer=TrellisStructureFlowTransformer(resolution=2, **flow),
        structure_decoder=Trellis2StructureDecoder(latent_channels=8, channels=(16, 8, 4), num_res_blocks=1, num_res_blocks_middle=1),
        latent_transformer=TrellisLatentFlowTransformer(resolution=8, io_block_channels=(24,), num_io_res_blocks=2, **flow),
        mesh_decoder=TrellisMeshDecoder(resolution=8, model_channels=256, num_blocks=2, num_heads=4, window_size=4,
                                        latent_mean=[0.1] * 8, latent_std=[2.0] * 8),
        scheduler=FlowMatchEulerScheduler(timestep_scale=1000.0),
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
