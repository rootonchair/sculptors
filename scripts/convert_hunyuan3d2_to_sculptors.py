"""Convert a shape model of the original Hunyuan3D 2.0 family to a sculptors pipeline folder.

    python scripts/convert_hunyuan3d2_to_sculptors.py --source tencent/Hunyuan3D-2 --variant hunyuan3d-dit-v2-0 --output ./Hunyuan3D-2
    python scripts/convert_hunyuan3d2_to_sculptors.py --source tencent/Hunyuan3D-2mini --variant hunyuan3d-dit-v2-mini-turbo \
        --vae hunyuan3d-vae-v2-mini-turbo --output ./Hunyuan3D-2mini-Turbo

Each variant folder of the original (``hunyuan3d-dit-v2-0``, ``-fast``, ``-turbo``; ``v2-mini``; ``v2-mv``) holds a
YAML config and one ``model.fp16.safetensors`` with the flow transformer (``model.``), the shape VAE (``vae.``) and
the DINOv2-giant image encoder (``conditioner.``). This script writes each part under its own folder with the
parameter names unchanged, drops the VAE's point encoder, and writes the image encoder as a 🤗 Transformers
``Dinov2Model``. ``--vae`` takes the VAE from another folder of the original repository instead, such as the turbo
VAEs of FlashVDM (``--vae-source`` names another repository: 2mv uses ``tencent/Hunyuan3D-2``'s).

The weights are under the Tencent Hunyuan 3D 2.0 community licence; its text is copied into the folder.
"""

from __future__ import annotations

import argparse
import os

import torch
import yaml
from conversion_utils import start_conversion, write_index, write_model_config
from safetensors.torch import load_file, save_file

from sculptors.models import Hunyuan3D2Transformer, Hunyuan3DShapeVAE
from sculptors.pipelines.hunyuan3d import Hunyuan3DImageProcessor
from sculptors.schedulers import FlowMatchConsistencyScheduler, FlowMatchEulerScheduler
from sculptors.utils.hub_utils import resolve_repo

RELEASED_DTYPE = "float16"  # the original's from_pretrained default
_VAE_KEYS = ("num_latents", "embed_dim", "width", "heads", "num_decoder_layers", "num_freqs", "include_pi", "qkv_bias", "qk_norm",
             "geo_decoder_mlp_expand_ratio", "geo_decoder_ln_post", "geo_decoder_downsample_ratio", "scale_factor")


def _split(state: dict) -> dict:
    parts = {}
    for key, value in state.items():
        part, rest = key.split(".", 1)
        parts.setdefault(part, {})[rest] = value
    return parts


def _check(name: str, model: torch.nn.Module, state: dict) -> None:
    expected = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    found = {k: tuple(v.shape) for k, v in state.items()}
    if expected != found:
        missing, unexpected = sorted(set(expected) - set(found)), sorted(set(found) - set(expected))
        wrong = sorted(k for k in set(expected) & set(found) if expected[k] != found[k])
        raise ValueError(f"{name}: missing {missing[:5]}, unexpected {unexpected[:5]}, wrong shapes {wrong[:5]}")


def _vae_config(params: dict, num_latents: int) -> dict:
    if params.get("label_type", "binary") != "binary":
        raise ValueError("only binary occupancy VAEs are supported")
    config = {k: params[k] for k in _VAE_KEYS if k in params}
    config["num_latents"] = num_latents  # the transformer's token count, from the pipeline config
    config["torso_dtype"] = RELEASED_DTYPE
    return config


def convert_hunyuan3d2(source: str, variant: str, output_dir: str, vae: str = None, vae_source: str = None, **hub_kwargs) -> str:
    """Convert one variant of an original Hunyuan3D 2.0 repo (Hub id or local folder) into ``output_dir``."""
    from transformers import Dinov2Config, Dinov2Model

    src = resolve_repo(source, allow_patterns=[f"{variant}/config.yaml", f"{variant}/model.fp16.safetensors", "LICENSE*"], **hub_kwargs)
    with open(os.path.join(src, variant, "config.yaml")) as f:
        cfg = yaml.safe_load(f)
    if cfg["model"]["target"].split(".")[-1] != "Hunyuan3DDiT" or cfg["vae"]["target"].split(".")[-1] != "ShapeVAE":
        raise ValueError(f"{variant}: not a Hunyuan3D 2.0 shape model")
    parts = _split(load_file(os.path.join(src, variant, "model.fp16.safetensors")))

    mp = dict(cfg["model"]["params"])
    if mp.get("axes_dim", [mp["hidden_size"] // mp["num_heads"]]) != [mp["hidden_size"] // mp["num_heads"]]:
        raise ValueError("unexpected axes_dim")
    t_config = {k: mp[k] for k in ("in_channels", "context_in_dim", "hidden_size", "mlp_ratio", "num_heads", "depth",
                                   "depth_single_blocks", "qkv_bias") if k in mp}
    t_config.update(time_factor=float(mp.get("time_factor", 1000)), guidance_embed=bool(mp.get("guidance_embed", False)),
                    torso_dtype=RELEASED_DTYPE)
    num_latents = cfg["vae"]["params"]["num_latents"]
    vae_params, vae_state = dict(cfg["vae"]["params"]), {k: v for k, v in parts["vae"].items() if not k.startswith(("encoder.", "pre_kl."))}
    if vae is not None:  # another VAE of the original, such as a turbo VAE for FlashVDM
        vsrc = resolve_repo(vae_source or source, allow_patterns=[f"{vae}/config.yaml", f"{vae}/model.fp16.safetensors"])
        with open(os.path.join(vsrc, vae, "config.yaml")) as f:
            vae_params = yaml.safe_load(f)["params"]
        vae_state = {k: v for k, v in load_file(os.path.join(vsrc, vae, "model.fp16.safetensors")).items()
                     if not k.startswith(("encoder.", "pre_kl."))}
    start_conversion(output_dir)
    for name, cls, config, state in [("transformer", Hunyuan3D2Transformer, t_config, parts["model"]),
                                     ("vae", Hunyuan3DShapeVAE, _vae_config(vae_params, num_latents), vae_state)]:
        with torch.device("meta"):
            _check(name, cls(**config), state)
        write_model_config(os.path.join(output_dir, name), cls.__name__, config)
        save_file({k: v.contiguous() for k, v in state.items()}, os.path.join(output_dir, name, "model.safetensors"))

    enc = cfg["conditioner"]["params"]["main_image_encoder"]
    if enc["type"] not in ("DinoImageEncoder", "DinoImageEncoderMV") or not enc["kwargs"].get("use_cls_token", True):
        raise ValueError(f"unsupported image encoder {enc['type']}")
    multiview = enc["type"] == "DinoImageEncoderMV"
    if multiview and enc["kwargs"].get("view_num", 4) != 4:
        raise ValueError("only four views are supported")
    dino = Dinov2Model(Dinov2Config(**{k: v for k, v in enc["kwargs"]["config"].items() if k != "torch_dtype"}))
    prefix = "main_image_encoder.model."
    result = dino.load_state_dict({k[len(prefix):]: v for k, v in parts["conditioner"].items() if k.startswith(prefix)}, strict=False)
    if result.missing_keys or [k for k in result.unexpected_keys if "mask_token" not in k]:
        raise ValueError(f"image encoder: missing {result.missing_keys[:5]}, unexpected {result.unexpected_keys[:5]}")
    dino.to(torch.float16).save_pretrained(os.path.join(output_dir, "image_encoder"), safe_serialization=True)

    ip = cfg["image_processor"]["params"]
    Hunyuan3DImageProcessor(size=ip["size"], border_ratio=ip.get("border_ratio") or 0.15,
                            encoder_size=enc["kwargs"].get("image_size", 518)).save_pretrained(os.path.join(output_dir, "image_processor"))
    sp, kind = cfg["scheduler"]["params"], cfg["scheduler"]["target"].split(".")[-1]
    if kind == "ConsistencyFlowMatchEulerDiscreteScheduler":
        scheduler = FlowMatchConsistencyScheduler(num_train_timesteps=sp["num_train_timesteps"], pcm_timesteps=sp["pcm_timesteps"])
    elif kind == "FlowMatchEulerDiscreteScheduler":
        scheduler = FlowMatchEulerScheduler(timestep_scale=float(sp["num_train_timesteps"]))
    else:
        raise ValueError(f"unsupported scheduler {kind}")
    scheduler.save_pretrained(os.path.join(output_dir, "scheduler"))
    for name in os.listdir(src):
        if name.upper().startswith("LICENSE"):
            with open(os.path.join(src, name), "rb") as f_in, open(os.path.join(output_dir, "LICENSE"), "wb") as f_out:
                f_out.write(f_in.read())
    write_index(output_dir, "Hunyuan3D2MVPipeline" if multiview else "Hunyuan3D2Pipeline", f"{source}/{variant}", {
        "image_processor": ["sculptors", "Hunyuan3DImageProcessor"],
        "image_encoder": ["transformers", "Dinov2Model"],
        "transformer": ["sculptors", "Hunyuan3D2Transformer"],
        "vae": ["sculptors", "Hunyuan3DShapeVAE"],
        "scheduler": ["sculptors", type(scheduler).__name__],
        "background_remover": None,
    }, dtype=RELEASED_DTYPE)
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", default="tencent/Hunyuan3D-2", help="the original repository: a Hub id or a local folder")
    parser.add_argument("--variant", default="hunyuan3d-dit-v2-0", help="the folder of the shape model in it")
    parser.add_argument("--vae", default=None, help="another VAE folder of the original, such as hunyuan3d-vae-v2-0-turbo")
    parser.add_argument("--vae-source", default=None, help="the repository of --vae, if not --source")
    parser.add_argument("--output", required=True, help="the folder to write the sculptors pipeline to")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--cache_dir", default=None)
    args = parser.parse_args()
    print("wrote", convert_hunyuan3d2(args.source, args.variant, args.output, args.vae, args.vae_source,
                                      revision=args.revision, cache_dir=args.cache_dir))


if __name__ == "__main__":
    main()
