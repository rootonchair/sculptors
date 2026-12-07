"""Converter: the original ``VAST-AI/TripoSG`` repo (diffusers layout) -> a sculptors pipeline folder.

The sculptors models keep the original parameter names, so the weight files are
reused as they are (hard-linked when possible, copied otherwise). Only the
configs and the index are rewritten.
"""

from __future__ import annotations

import inspect
import json
import os
import shutil
from typing import Optional

from ..utils.hub_utils import resolve_repo
from . import converted_cache_dir, is_converted, register_converter, start_conversion, write_index, write_model_config

REPO_ID = "VAST-AI/TripoSG"
_FILES = ["model_index.json", "*/config.json", "*/scheduler_config.json", "*/preprocessor_config.json", "*/*.safetensors"]


# The original inference script runs the whole pipeline, image encoder included, in half precision.
RELEASED_DTYPE = "float16"


def _place(src: str, dst: str) -> None:
    """Put the file ``src`` at ``dst`` without duplicating it on disk when the filesystem allows."""
    if os.path.lexists(dst):
        os.remove(dst)
    try:
        os.link(os.path.realpath(src), dst)
    except OSError:
        shutil.copyfile(src, dst)


def _read(path: str) -> dict:
    with open(path) as f:
        return {k: v for k, v in json.load(f).items() if not k.startswith("_")}


def convert_triposg(source: str = REPO_ID, output_dir: Optional[str] = None, **hub_kwargs) -> str:
    """Convert an original TripoSG repo (Hub id or local folder) and return the sculptors pipeline folder."""
    from ..models import TripoSGTransformer, TripoSGVAE
    from ..pipelines.triposg import TripoSGImageProcessor
    from ..schedulers import FlowMatchEulerScheduler

    output_dir = output_dir or converted_cache_dir(REPO_ID)
    if is_converted(output_dir):
        return output_dir
    start_conversion(output_dir)
    src = resolve_repo(source, allow_patterns=_FILES, **hub_kwargs)

    for name, cls in (("transformer", TripoSGTransformer), ("vae", TripoSGVAE)):
        config = _read(os.path.join(src, name, "config.json"))
        if config.pop("embedding_type", "frequency") != "frequency":
            raise ValueError("only the frequency point embedding is supported")
        unknown = set(config) - set(inspect.signature(cls.__init__).parameters)
        if unknown:
            raise ValueError(f"{name} config has keys this port does not know: {sorted(unknown)}")
        config["torso_dtype"] = RELEASED_DTYPE  # read by from_pretrained(dtype="auto")
        write_model_config(os.path.join(output_dir, name), cls.__name__, config)
        _place(os.path.join(src, name, "diffusion_pytorch_model.safetensors"), os.path.join(output_dir, name, "model.safetensors"))

    # DINOv2 stays a transformers model in its own folder.
    os.makedirs(os.path.join(output_dir, "image_encoder"), exist_ok=True)
    for file in ("config.json", "model.safetensors"):
        _place(os.path.join(src, "image_encoder_dinov2", file), os.path.join(output_dir, "image_encoder", file))

    scheduler = _read(os.path.join(src, "scheduler", "scheduler_config.json"))
    if scheduler.get("use_dynamic_shifting"):
        raise ValueError("dynamic timestep shifting is not supported")
    converted = FlowMatchEulerScheduler(shift=float(scheduler["shift"]), timestep_scale=float(scheduler["num_train_timesteps"]),
                                    prediction="data_minus_noise")
    converted.save_pretrained(os.path.join(output_dir, "scheduler"))

    pre = _read(os.path.join(src, "feature_extractor_dinov2", "preprocessor_config.json"))
    processor = TripoSGImageProcessor(size=pre["crop_size"]["height"], resize_shortest_edge=pre["size"]["shortest_edge"],
                                      image_mean=pre["image_mean"], image_std=pre["image_std"])
    processor.save_pretrained(os.path.join(output_dir, "processor"))

    write_index(output_dir, "TripoSGPipeline", REPO_ID, {
        "processor": ["sculptors", "TripoSGImageProcessor"],
        "image_encoder": ["transformers", "Dinov2Model"],
        "transformer": ["sculptors", "TripoSGTransformer"],
        "vae": ["sculptors", "TripoSGVAE"],
        "scheduler": ["sculptors", "FlowMatchEulerScheduler"],
        "background_remover": None,
    }, dtype=RELEASED_DTYPE)
    return output_dir


@register_converter(REPO_ID)
def _convert(repo_id: str, **hub_kwargs) -> str:
    return convert_triposg(repo_id, **hub_kwargs)
