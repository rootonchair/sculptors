"""Convert the original ``VAST-AI/TripoSG`` repository (diffusers layout) to a sculptors pipeline folder.

    python scripts/convert_triposg_to_sculptors.py --output ./TripoSG

The sculptors models keep the original parameter names, so the weight files are reused as they are (hard-linked
when possible, copied otherwise). Only the configs and the index are rewritten.
"""

from __future__ import annotations

import argparse
import inspect
import os

from conversion_utils import place, read_json, start_conversion, write_index, write_model_config

from sculptors.models import TripoSGTransformer, TripoSGVAE
from sculptors.pipelines.triposg import TripoSGImageProcessor
from sculptors.schedulers import FlowMatchEulerScheduler
from sculptors.utils.hub_utils import resolve_repo

REPO_ID = "VAST-AI/TripoSG"
_FILES = ["model_index.json", "*/config.json", "*/scheduler_config.json", "*/preprocessor_config.json", "*/*.safetensors"]


# The original inference script runs the whole pipeline, image encoder included, in half precision.
RELEASED_DTYPE = "float16"


def convert_triposg(source: str, output_dir: str, **hub_kwargs) -> str:
    """Convert an original TripoSG repo (Hub id or local folder) into ``output_dir`` and return it."""
    start_conversion(output_dir)
    src = resolve_repo(source, allow_patterns=_FILES, **hub_kwargs)

    for name, cls in (("transformer", TripoSGTransformer), ("vae", TripoSGVAE)):
        config = read_json(os.path.join(src, name, "config.json"))
        if config.pop("embedding_type", "frequency") != "frequency":
            raise ValueError("only the frequency point embedding is supported")
        unknown = set(config) - set(inspect.signature(cls.__init__).parameters)
        if unknown:
            raise ValueError(f"{name} config has keys this port does not know: {sorted(unknown)}")
        config["torso_dtype"] = RELEASED_DTYPE  # read by from_pretrained(dtype="auto")
        write_model_config(os.path.join(output_dir, name), cls.__name__, config)
        place(os.path.join(src, name, "diffusion_pytorch_model.safetensors"), os.path.join(output_dir, name, "model.safetensors"))

    # DINOv2 stays a transformers model in its own folder.
    os.makedirs(os.path.join(output_dir, "image_encoder"), exist_ok=True)
    for file in ("config.json", "model.safetensors"):
        place(os.path.join(src, "image_encoder_dinov2", file), os.path.join(output_dir, "image_encoder", file))

    scheduler = read_json(os.path.join(src, "scheduler", "scheduler_config.json"))
    if scheduler.get("use_dynamic_shifting"):
        raise ValueError("dynamic timestep shifting is not supported")
    converted = FlowMatchEulerScheduler(shift=float(scheduler["shift"]), timestep_scale=float(scheduler["num_train_timesteps"]),
                                    prediction="data_minus_noise")
    converted.save_pretrained(os.path.join(output_dir, "scheduler"))

    pre = read_json(os.path.join(src, "feature_extractor_dinov2", "preprocessor_config.json"))
    processor = TripoSGImageProcessor(size=pre["crop_size"]["height"], resize_shortest_edge=pre["size"]["shortest_edge"],
                                      image_mean=pre["image_mean"], image_std=pre["image_std"])
    processor.save_pretrained(os.path.join(output_dir, "image_processor"))

    write_index(output_dir, "TripoSGPipeline", REPO_ID, {
        "image_processor": ["sculptors", "TripoSGImageProcessor"],
        "image_encoder": ["transformers", "Dinov2Model"],
        "transformer": ["sculptors", "TripoSGTransformer"],
        "vae": ["sculptors", "TripoSGVAE"],
        "scheduler": ["sculptors", "FlowMatchEulerScheduler"],
        "background_remover": None,
    }, dtype=RELEASED_DTYPE)
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", default=REPO_ID, help="the original repository: a Hub id or a local folder")
    parser.add_argument("--output", required=True, help="the folder to write the sculptors pipeline to")
    parser.add_argument("--revision", default=None, help="a branch, tag or commit of the original repository")
    parser.add_argument("--cache_dir", default=None, help="where Hub downloads are cached")
    args = parser.parse_args()
    folder = convert_triposg(args.source, args.output, revision=args.revision, cache_dir=args.cache_dir)
    print("wrote", folder)


if __name__ == "__main__":
    main()
