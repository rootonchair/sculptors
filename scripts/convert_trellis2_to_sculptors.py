"""Convert the original ``microsoft/TRELLIS.2-4B`` repository to a sculptors pipeline folder.

    python scripts/convert_trellis2_to_sculptors.py --output ./TRELLIS.2-4B

The sculptors models keep the original parameter names and layouts, so the weight files are
reused as they are (hard-linked when possible, copied otherwise); only configs and the index
are written. Two other repos are read: the structure decoder comes from
``microsoft/TRELLIS-image-large`` and the image encoder is DINOv3, a gated repo with its own
licence that the user's Hugging Face account must have been granted access to.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os

from conversion_utils import place, start_conversion, write_index, write_model_config

from sculptors import models
from sculptors.pipelines.trellis2 import Trellis2ImageProcessor
from sculptors.schedulers import FlowMatchEulerScheduler
from sculptors.utils.hub_utils import resolve_repo

REPO_ID = "microsoft/TRELLIS.2-4B"
# component -> (key in the original pipeline.json, sculptors class name)
MODELS = {
    "structure_transformer": ("sparse_structure_flow_model", "Trellis2FlowTransformer"),
    "structure_decoder": ("sparse_structure_decoder", "Trellis2StructureDecoder"),
    "shape_transformer_512": ("shape_slat_flow_model_512", "Trellis2FlowTransformer"),
    "shape_transformer_1024": ("shape_slat_flow_model_1024", "Trellis2FlowTransformer"),
    "shape_decoder": ("shape_slat_decoder", "Trellis2SparseDecoder"),
    "texture_transformer_512": ("tex_slat_flow_model_512", "Trellis2FlowTransformer"),
    "texture_transformer_1024": ("tex_slat_flow_model_1024", "Trellis2FlowTransformer"),
    "texture_decoder": ("tex_slat_decoder", "Trellis2SparseDecoder"),
}
_NORMALIZATION = {"shape_decoder": "shape_slat_normalization", "texture_decoder": "tex_slat_normalization"}


def _locate(path: str, main: str, **hub_kwargs) -> str:
    """Local path of ``<path>.json`` / ``.safetensors`` without the extension. ``path`` is relative to the main
    repo, or ``org/name/rest`` for a file of another repo (as in the original pipeline.json)."""
    if os.path.isfile(os.path.join(main, path + ".json")):
        return os.path.join(main, path)
    org, name, rest = path.split("/", 2)
    return os.path.join(resolve_repo(f"{org}/{name}", allow_patterns=[rest + ".json", rest + ".safetensors"], **hub_kwargs), rest)


def convert_components(args: dict, src: str, output_dir: str, models_map: dict, link_encoder: bool = False, **hub_kwargs) -> dict:
    """Write the models, the image encoder and the scheduler of an original TRELLIS.2-style ``pipeline.json``
    into ``output_dir`` and return their index entries. Pixal3D's repo has the same layout.

    ``link_encoder``: leave the image encoder out and name its repo in the index instead. For a folder that
    will be published: DINOv3 is gated under its own licence and is not ours to redistribute."""
    if args["image_cond_model"]["name"] != "DinoV3FeatureExtractor":
        raise ValueError(f"unsupported image encoder {args['image_cond_model']['name']}")
    components = {}
    for name, (key, cls_name) in models_map.items():
        base = _locate(args["models"][key], src, **hub_kwargs)
        with open(base + ".json") as f:
            original = json.load(f)["args"]
        cls = getattr(models, cls_name)
        config = {k: v for k, v in original.items() if k in inspect.signature(cls.__init__).parameters}
        # the precision the weights were released for; ``from_pretrained(dtype="auto")`` applies it
        released = {"bf16": "bfloat16", "fp16": "float16", "half": "float16"}.get(original.get("dtype"), original.get("dtype"))
        config["torso_dtype"] = "float16" if original.get("use_fp16") else released if released in ("bfloat16", "float16") else None
        if name in _NORMALIZATION:
            stats = args[_NORMALIZATION[name]]
            config.update(latent_mean=stats["mean"], latent_std=stats["std"])
            if set(original.get("block_type", [])) - {"SparseConvNeXtBlock3d"} or set(original["up_block_type"]) - {"SparseResBlockC2S3d"}:
                raise ValueError(f"{name}: only ConvNeXt blocks with channel-to-space upsampling are supported")
        elif cls_name == "Trellis2FlowTransformer":
            if not (original.get("pe_mode") == "rope" and original.get("share_mod")):
                raise ValueError(f"{name}: only rotary position embeddings with shared modulation are supported")
            mode = original.get("image_attn_mode", "cross")
            if mode == "proj":  # Pixal3D: features projected onto the voxels, the image tokens' width by default
                config["proj_channels"] = original.get("proj_in_channels") or original["cond_channels"]
            elif mode != "cross":
                raise ValueError(f"{name}: unsupported image attention {mode!r}")
            from safetensors import safe_open

            with safe_open(base + ".safetensors", "pt") as f:
                if "rope_phases" in f.keys():
                    config["stored_phases"] = True
        write_model_config(os.path.join(output_dir, name), cls_name, config)
        place(base + ".safetensors", os.path.join(output_dir, name, "model.safetensors"))
        components[name] = ["sculptors", cls_name]

    # DINOv3 stays a transformers model in its own folder.
    encoder_entry = ["transformers", "DINOv3ViTModel"]
    encoder_repo = args["image_cond_model"]["args"]["model_name"]
    if link_encoder:
        encoder_entry.append(encoder_repo)
    else:
        encoder = resolve_repo(encoder_repo, allow_patterns=["config.json", "model.safetensors"], **hub_kwargs)
        os.makedirs(os.path.join(output_dir, "image_encoder"), exist_ok=True)
        for file in ("config.json", "model.safetensors"):
            place(os.path.join(encoder, file), os.path.join(output_dir, "image_encoder", file))

    for stage in ("sparse_structure_sampler", "shape_slat_sampler", "tex_slat_sampler"):
        if args[stage]["name"] != "FlowEulerGuidanceIntervalSampler":
            raise ValueError(f"unsupported sampler {args[stage]['name']}")
    # Shift, steps and guidance differ per stage; they are the defaults of the pipeline's stage methods.
    FlowMatchEulerScheduler(timestep_scale=1000.0).save_pretrained(os.path.join(output_dir, "scheduler"))
    return {"image_encoder": encoder_entry, **components, "scheduler": ["sculptors", "FlowMatchEulerScheduler"]}


def convert_trellis2(source: str, output_dir: str, link_encoder: bool = False, **hub_kwargs) -> str:
    """Convert an original TRELLIS.2 repo (Hub id or local folder) into ``output_dir`` and return it.

    ``link_encoder``: see ``convert_components``."""
    start_conversion(output_dir)
    src = resolve_repo(source, allow_patterns=["pipeline.json", "ckpts/*"], **hub_kwargs)
    with open(os.path.join(src, "pipeline.json")) as f:
        args = json.load(f)["args"]
    components = convert_components(args, src, output_dir, MODELS, link_encoder, **hub_kwargs)
    Trellis2ImageProcessor().save_pretrained(os.path.join(output_dir, "image_processor"))
    write_index(output_dir, "Trellis2Pipeline", REPO_ID,
                {"image_processor": ["sculptors", "Trellis2ImageProcessor"], **components, "background_remover": None})
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", default=REPO_ID, help="the original repository: a Hub id or a local folder")
    parser.add_argument("--output", required=True, help="the folder to write the sculptors pipeline to")
    parser.add_argument("--revision", default=None, help="a branch, tag or commit of the original repository")
    parser.add_argument("--cache_dir", default=None, help="where Hub downloads are cached")
    parser.add_argument("--link_encoder", action="store_true",
                        help="leave the gated DINOv3 encoder out and name its repository in the index: for a folder that will be published")
    args = parser.parse_args()
    folder = convert_trellis2(args.source, args.output, link_encoder=args.link_encoder, revision=args.revision, cache_dir=args.cache_dir)
    print("wrote", folder)


if __name__ == "__main__":
    main()
