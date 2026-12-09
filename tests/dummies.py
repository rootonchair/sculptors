"""Every model pipeline with tiny random components and small inputs, for the shared checks in
``test_pipeline_common.py`` (as diffusers' ``get_dummy_components`` / ``get_dummy_inputs``).

Each entry builds a pipeline and the arguments of a fast call. The checks compare latents (``output_type="latent"``),
so they exercise the samplings and the conditioning without the slow mesh finishing.
"""

from dataclasses import dataclass, field
from typing import Callable, Dict

import torch
from transformers import DINOv3ViTConfig, DINOv3ViTModel

import sculptors as sc
from sculptors.models import NAFUpsampler, Trellis2FlowTransformer, Trellis2StructureDecoder
from sculptors.testing import sphere_mesh, tiny_trellis_text_pipeline


def flat(value) -> torch.Tensor:
    """Every number inside an output (tensors, sparse tensors, lists, dicts) as one float64 vector."""
    if value is None:
        return torch.zeros(0, dtype=torch.float64)
    if isinstance(value, (int, float)):
        return torch.tensor([float(value)], dtype=torch.float64)
    if hasattr(value, "feats"):
        return torch.cat([value.feats.flatten().double(), value.coords.flatten().double()])
    if torch.is_tensor(value):
        return value.flatten().double()
    items = value.values() if isinstance(value, dict) else value
    return torch.cat([flat(v) for v in items]) if len(items) else torch.zeros(0, dtype=torch.float64)


def tiny_dinov3():
    """A transformers DINOv3 with one layer: the real image path of TRELLIS.2 and Pixal3D."""
    return DINOv3ViTModel(DINOv3ViTConfig(hidden_size=32, num_hidden_layers=1, num_attention_heads=4, intermediate_size=64,
                                          patch_size=16, num_register_tokens=4, image_size=64)).eval()


def _flow(cin, cout, resolution, proj=None):
    return Trellis2FlowTransformer(resolution=resolution, in_channels=cin, out_channels=cout, model_channels=48, cond_channels=32,
                                   num_blocks=1, num_heads=4, mlp_ratio=2.0, proj_channels=proj).eval()


def _structure_decoder():
    return Trellis2StructureDecoder(latent_channels=8, channels=(16, 8, 4), num_res_blocks=1, num_res_blocks_middle=1).eval()


def tiny_trellis2():
    from test_trellis2 import tiny_decoder

    torch.manual_seed(0)
    return sc.Trellis2Pipeline(
        image_processor=sc.Trellis2ImageProcessor(size=32), image_encoder=tiny_dinov3(),
        structure_transformer=_flow(8, 8, 4), structure_decoder=_structure_decoder(),
        shape_transformer_512=_flow(4, 4, 32), shape_decoder=tiny_decoder(out_channels=7),
        texture_transformer_512=_flow(8, 4, 32), texture_decoder=tiny_decoder(out_channels=6, pred_subdiv=False),
        scheduler=sc.FlowMatchEulerScheduler(timestep_scale=1000.0))


def tiny_pixal3d():
    from test_trellis2 import tiny_decoder

    torch.manual_seed(0)
    return sc.Pixal3DPipeline(
        image_processor=sc.Pixal3DImageProcessor(size=32), image_encoder=tiny_dinov3(),
        structure_transformer=_flow(8, 8, 4, 32), structure_decoder=_structure_decoder(),
        shape_transformer_512=_flow(4, 4, 32, 64), shape_transformer_1024=_flow(4, 4, 64, 64), shape_decoder=tiny_decoder(out_channels=7),
        texture_transformer_1024=_flow(8, 4, 64, 64), texture_decoder=tiny_decoder(out_channels=6, pred_subdiv=False),
        scheduler=sc.FlowMatchEulerScheduler(timestep_scale=1000.0), feature_upsampler=NAFUpsampler(dim=32, kernel_size=3, img_layers=1).eval())


@dataclass
class Dummy:
    """A tiny pipeline and a fast call of it."""

    build: Callable[[], sc.Pipeline]
    inputs: Callable[[], Dict]  # the task's input (by keyword) and small settings
    other_input: Callable[[], Dict] = None  # a second, different input, for batches
    stock_scheduler: type = sc.FlowMatchEulerScheduler
    extra: Dict = field(default_factory=dict)


def _disc(**kw):
    from test_hunyuan3d import rgba_disc

    return rgba_disc(**kw)


def _cutout():
    from test_trellis2 import cutout

    return cutout()


def _triposg():
    from test_triposg import tiny_triposg

    return tiny_triposg()


def _hunyuan(kind):
    import test_hunyuan3d as h

    if kind == "2.1":
        return h.tiny_pipeline()
    if kind == "mv":
        return h.tiny_pipeline2(cls=sc.Hunyuan3D2MVPipeline)
    return h.tiny_pipeline2(turbo=kind == "turbo")


def _idol():
    from test_idol import tiny_pipeline

    return tiny_pipeline()


def _triflow():
    from test_triflow import tiny_triflow_pipeline

    return tiny_triflow_pipeline()


DUMMIES = {
    "TripoSG": Dummy(_triposg, lambda: dict(image=_disc(), num_inference_steps=2, num_tokens=8),
                     lambda: dict(image=_disc(centre=(30, 30)))),
    "TRELLIS.2": Dummy(tiny_trellis2, lambda: dict(image=_cutout(), pipeline_type="512", num_inference_steps=2, texture=False),
                       lambda: dict(image=_cutout().rotate(90))),
    "Pixal3D": Dummy(tiny_pixal3d, lambda: dict(image=_cutout(), pipeline_type="1024_cascade", num_inference_steps=2, texture=False),
                     lambda: dict(image=_cutout().rotate(90))),
    "TRELLIS-text": Dummy(tiny_trellis_text_pipeline, lambda: dict(prompt="a chair", num_inference_steps=2),
                          lambda: dict(prompt="a lamp")),
    "Hunyuan3D-2.1": Dummy(lambda: _hunyuan("2.1"), lambda: dict(image=_disc(), num_inference_steps=3),
                           lambda: dict(image=_disc(centre=(30, 30)))),
    "Hunyuan3D-2": Dummy(lambda: _hunyuan("2"), lambda: dict(image=_disc(), num_inference_steps=3),
                         lambda: dict(image=_disc(centre=(30, 30)))),
    "Hunyuan3D-2-Turbo": Dummy(lambda: _hunyuan("turbo"), lambda: dict(image=_disc(), num_inference_steps=3),
                               lambda: dict(image=_disc(centre=(30, 30))), stock_scheduler=sc.FlowMatchConsistencyScheduler),
    "Hunyuan3D-2mv": Dummy(lambda: _hunyuan("mv"), lambda: dict(image={"front": _disc(), "back": _disc(centre=(30, 30))}, num_inference_steps=3),
                           lambda: dict(image={"front": _disc(centre=(40, 20)), "back": _disc()})),
    "IDOL": Dummy(_idol, lambda: dict(image=_disc(), num_inference_steps=3, num_gaussians=32),
                  lambda: dict(image=_disc(centre=(30, 30)))),
    "TriFlow": Dummy(_triflow, lambda: dict(mesh=sphere_mesh(8, radius=0.4), num_inference_steps=2, face_count=300),
                     lambda: dict(mesh=sphere_mesh(8, radius=0.3))),
}
