"""Convert the original ``microsoft/TRELLIS-text-xlarge`` repository to a sculptors pipeline folder.

    python scripts/convert_trellis_text_to_sculptors.py --output ./TRELLIS-text-xlarge

The sculptors models keep the original parameter names and layouts, so the weight files are reused as they are
(hard-linked when possible, copied otherwise); only configs and the index are written. Two other repos are read:
the decoders come from ``microsoft/TRELLIS-image-large``, and the text encoder is CLIP ViT-L/14
(``openai/clip-vit-large-patch14``), of which only the text model and the tokenizer are kept.

Of the three decoders the original pipeline names, only the mesh decoder is converted: the Gaussian and
radiance-field decoders have no port.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
from typing import Optional

from conversion_utils import place, start_conversion, write_index, write_model_config

from sculptors import models
from sculptors.schedulers import FlowMatchEulerScheduler
from sculptors.utils.hub_utils import resolve_repo

REPO_ID = "microsoft/TRELLIS-text-xlarge"
# component -> (key in the original pipeline.json, sculptors class name)
_MODELS = {
    "structure_transformer": ("sparse_structure_flow_model", "TrellisStructureFlowTransformer"),
    "structure_decoder": ("sparse_structure_decoder", "Trellis2StructureDecoder"),
    "latent_transformer": ("slat_flow_model", "TrellisLatentFlowTransformer"),
    "mesh_decoder": ("slat_decoder_mesh", "TrellisMeshDecoder"),
}
# What the pipeline's stage methods default to. A repo with other values would be sampled wrongly by default.
_SAMPLER_PARAMS = {"steps": 25, "cfg_strength": 7.5, "cfg_interval": [0.5, 0.95], "rescale_t": 3.0}
# Arguments the original models default to and the released configs may leave out.
_ORIGINAL_DEFAULTS = {"qk_rms_norm": False, "qk_rms_norm_cross": False, "mlp_ratio": 4.0, "num_io_res_blocks": 2}


def _locate(path: str, main: str, **hub_kwargs) -> str:
    """Local path of ``<path>.json`` / ``.safetensors`` without the extension. ``path`` is relative to the main
    repo, or ``org/name/rest`` for a file of another repo (as in the original pipeline.json)."""
    if os.path.isfile(os.path.join(main, path + ".json")):
        return os.path.join(main, path)
    org, name, rest = path.split("/", 2)
    org = "microsoft" if org == "JeffreyXiang" else org  # the repos moved; the pipeline.json keeps the old owner
    other = {k: v for k, v in hub_kwargs.items() if k != "revision"}  # the revision is the main repo's
    return os.path.join(resolve_repo(f"{org}/{name}", allow_patterns=[rest + ".json", rest + ".safetensors"], **other), rest)


def _model_config(cls, cls_name: str, original: dict, normalization: Optional[dict]) -> dict:
    """The sculptors config of a model from the ``args`` of its original JSON, refusing what the port does not cover."""
    if cls_name == "Trellis2StructureDecoder":
        config = {k: v for k, v in original.items() if k in inspect.signature(cls.__init__).parameters}
    else:
        if original.get("pe_mode", "ape") != "ape":
            raise ValueError(f"{cls_name}: only absolute position embeddings are supported")
        if original.get("share_mod") or original.get("use_skip_connection", True) is not True:
            raise ValueError(f"{cls_name}: shared modulation and models without skip connections are not supported")
        merged = {**_ORIGINAL_DEFAULTS, **original}
        if merged.get("num_heads") is None:
            merged["num_heads"] = merged["model_channels"] // merged.get("num_head_channels", 64)
        config = {k: v for k, v in merged.items() if k in inspect.signature(cls.__init__).parameters}
        if cls_name == "TrellisMeshDecoder":
            if original.get("attn_mode", "swin") != "swin" or original.get("qk_rms_norm"):
                raise ValueError("mesh_decoder: only shifted-window attention without query/key normalisation is supported")
            config["use_color"] = bool(original.get("representation_config", {}).get("use_color", False))
            config.update(latent_mean=normalization["mean"], latent_std=normalization["std"])
    # the precision the weights were released for; ``from_pretrained(dtype="auto")`` applies it
    config["torso_dtype"] = "float16" if original.get("use_fp16") else None
    return config


def convert_trellis_text(source: str, output_dir: str, **hub_kwargs) -> str:
    """Convert an original TRELLIS text-to-3D repo (Hub id or local folder) into ``output_dir`` and return it."""
    from transformers import AutoTokenizer, CLIPTextModel

    start_conversion(output_dir)
    src = resolve_repo(source, allow_patterns=["pipeline.json", "ckpts/*"], **hub_kwargs)
    with open(os.path.join(src, "pipeline.json")) as f:
        pipeline = json.load(f)
    if pipeline["name"] != "TrellisTextTo3DPipeline":
        raise ValueError(f"not a TRELLIS text-to-3D repo: its pipeline is {pipeline['name']}")
    args = pipeline["args"]
    for stage in ("sparse_structure_sampler", "slat_sampler"):
        if args[stage]["name"] != "FlowEulerGuidanceIntervalSampler" or args[stage]["params"] != _SAMPLER_PARAMS:
            raise ValueError(f"unsupported sampler settings for {stage}: {args[stage]}")
    components = {}
    for name, (key, cls_name) in _MODELS.items():
        base = _locate(args["models"][key], src, **hub_kwargs)
        with open(base + ".json") as f:
            original = json.load(f)["args"]
        config = _model_config(getattr(models, cls_name), cls_name, original, args.get("slat_normalization"))
        write_model_config(os.path.join(output_dir, name), cls_name, config)
        place(base + ".safetensors", os.path.join(output_dir, name, "model.safetensors"))
        components[name] = ["sculptors", cls_name]

    # CLIP stays a transformers model in its own folders: the text model alone, in safetensors, and its tokenizer.
    other = {k: v for k, v in hub_kwargs.items() if k != "revision"}
    text_encoder = CLIPTextModel.from_pretrained(args["text_cond_model"], **other)
    text_encoder.save_pretrained(os.path.join(output_dir, "text_encoder"), safe_serialization=True)
    tokenizer = AutoTokenizer.from_pretrained(args["text_cond_model"], **other)
    tokenizer.save_pretrained(os.path.join(output_dir, "tokenizer"))
    # Shift, steps and guidance are the defaults of the pipeline's stage methods.
    FlowMatchEulerScheduler(timestep_scale=1000.0).save_pretrained(os.path.join(output_dir, "scheduler"))
    write_index(output_dir, "TrellisTextTo3DPipeline", REPO_ID, {
        "tokenizer": ["transformers", type(tokenizer).__name__], "text_encoder": ["transformers", "CLIPTextModel"],
        **components, "scheduler": ["sculptors", "FlowMatchEulerScheduler"]})
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", default=REPO_ID, help="the original repository: a Hub id or a local folder")
    parser.add_argument("--output", required=True, help="the folder to write the sculptors pipeline to")
    parser.add_argument("--revision", default=None, help="a branch, tag or commit of the original repository")
    parser.add_argument("--cache_dir", default=None, help="where Hub downloads are cached")
    args = parser.parse_args()
    folder = convert_trellis_text(args.source, args.output, revision=args.revision, cache_dir=args.cache_dir)
    print("wrote", folder)


if __name__ == "__main__":
    main()
