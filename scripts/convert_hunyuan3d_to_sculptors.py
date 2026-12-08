"""Convert the shape model of the original ``tencent/Hunyuan3D-2.1`` repository to a sculptors pipeline folder.

    python scripts/convert_hunyuan3d_to_sculptors.py --output ./Hunyuan3D-2.1

The original ships one pickled checkpoint, ``hunyuan3d-dit-v2-1/model.fp16.ckpt``, holding the flow transformer
(``model``), the shape VAE (``vae``) and the DINOv2 image encoder (``conditioner``), with a YAML config. This script
loads it with ``weights_only=True`` (no code is unpickled), writes each part as safetensors under its own folder
with the parameter names unchanged, and drops the VAE's point encoder, which sculptors does not port. The image
encoder becomes a 🤗 Transformers ``Dinov2Model`` folder.

The weights are under the Tencent Hunyuan 3D 2.1 community licence; its text is copied into the folder.
"""

from __future__ import annotations

import argparse
import inspect
import os

import torch
import yaml
from conversion_utils import start_conversion, write_index, write_model_config
from safetensors.torch import save_file

from sculptors.models import Hunyuan3DShapeVAE, Hunyuan3DTransformer
from sculptors.pipelines.hunyuan3d import Hunyuan3DImageProcessor
from sculptors.schedulers import FlowMatchEulerScheduler
from sculptors.utils.hub_utils import resolve_repo

REPO_ID = "tencent/Hunyuan3D-2.1"
SUBFOLDER = "hunyuan3d-dit-v2-1"
RELEASED_DTYPE = "float16"  # the original's from_pretrained default: every network in float16

# Options of the original classes this port does not implement, with the values it supports.
_TRANSFORMER_FIXED = {"use_pos_emb": False, "use_attention_pooling": False, "with_decoupled_ca": False,
                      "qk_norm_type": "rms", "norm_type": "layer"}
_VAE_FIXED = {"geo_decoder_downsample_ratio": 1, "label_type": "binary"}


def _check_fixed(name: str, params: dict, fixed: dict) -> None:
    for key, value in fixed.items():
        if params.get(key, value) != value:
            raise ValueError(f"{name}: {key}={params[key]!r} is not supported (only {value!r})")


def _config(cls, params: dict, rename: dict, drop: set) -> dict:
    allowed = set(inspect.signature(cls.__init__).parameters)
    config = {}
    for key, value in params.items():
        key = rename.get(key, key)
        if key in drop:
            continue
        if key not in allowed:
            raise ValueError(f"{cls.__name__}: the original config has {key!r}, which this port does not know")
        config[key] = value
    config["torso_dtype"] = RELEASED_DTYPE
    return config


def convert_hunyuan3d(source: str, output_dir: str, **hub_kwargs) -> str:
    """Convert the original Hunyuan3D 2.1 repo (Hub id or local folder) into ``output_dir`` and return it."""
    from transformers import Dinov2Config, Dinov2Model

    src = resolve_repo(source, allow_patterns=[f"{SUBFOLDER}/config.yaml", f"{SUBFOLDER}/model.fp16.ckpt", "LICENSE*"], **hub_kwargs)
    with open(os.path.join(src, SUBFOLDER, "config.yaml")) as f:
        cfg = yaml.safe_load(f)
    if cfg["model"]["target"].split(".")[-1] != "HunYuanDiTPlain" or cfg["vae"]["target"].split(".")[-1] != "ShapeVAE":
        raise ValueError("not a Hunyuan3D 2.1 shape model")
    tp, vp = dict(cfg["model"]["params"]), dict(cfg["vae"]["params"])
    _check_fixed("transformer", tp, _TRANSFORMER_FIXED)
    _check_fixed("vae", vp, _VAE_FIXED)
    enc = cfg["conditioner"]["params"]["main_image_encoder"]
    if enc["type"] != "DinoImageEncoder" or not enc["kwargs"].get("use_cls_token", True):
        raise ValueError(f"unsupported image encoder {enc['type']}")
    t_config = _config(Hunyuan3DTransformer, tp, {}, drop={"text_len", *_TRANSFORMER_FIXED, "mlp_ratio", "additional_cond_hidden_state",
                                                             "decoupled_ca_dim", "decoupled_ca_weight"})
    v_config = _config(Hunyuan3DShapeVAE, vp, {}, drop={"num_encoder_layers", "pc_size", "pc_sharpedge_size", "point_feats",
                                                         "downsample_ratio", "drop_path_rate", "use_ln_post", "ckpt_path",
                                                         *_VAE_FIXED})

    ckpt = torch.load(os.path.join(src, SUBFOLDER, "model.fp16.ckpt"), map_location="cpu", weights_only=True)
    parts = {
        "transformer": (Hunyuan3DTransformer, t_config, ckpt["model"]),
        "vae": (Hunyuan3DShapeVAE, v_config, {k: v for k, v in ckpt["vae"].items()
                                               if not k.startswith(("encoder.", "pre_kl."))}),
    }
    start_conversion(output_dir)
    for name, (cls, config, state) in parts.items():
        with torch.device("meta"):
            expected = {k: tuple(v.shape) for k, v in cls(**config).state_dict().items()}
        found = {k: tuple(v.shape) for k, v in state.items()}
        if expected != found:
            missing, unexpected = sorted(set(expected) - set(found)), sorted(set(found) - set(expected))
            wrong = sorted(k for k in set(expected) & set(found) if expected[k] != found[k])
            raise ValueError(f"{name}: missing {missing[:5]}, unexpected {unexpected[:5]}, wrong shapes {wrong[:5]}")
        write_model_config(os.path.join(output_dir, name), cls.__name__, config)
        save_file({k: v.contiguous() for k, v in state.items()}, os.path.join(output_dir, name, "model.safetensors"))

    # DINOv2-large as a transformers model, with the config the original builds it from
    dino_cfg = {k: v for k, v in enc["kwargs"]["config"].items() if k != "torch_dtype"}
    dino = Dinov2Model(Dinov2Config(**dino_cfg))
    state = {k[len("main_image_encoder.model."):]: v for k, v in ckpt["conditioner"].items()
             if k.startswith("main_image_encoder.model.")}
    result = dino.load_state_dict(state, strict=False)
    if result.missing_keys or [k for k in result.unexpected_keys if "mask_token" not in k]:
        raise ValueError(f"image encoder: missing {result.missing_keys[:5]}, unexpected {result.unexpected_keys[:5]}")
    dino.to(torch.float16).save_pretrained(os.path.join(output_dir, "image_encoder"), safe_serialization=True)

    image_size = enc["kwargs"].get("image_size", 518)
    ip = cfg["image_processor"]["params"]
    Hunyuan3DImageProcessor(size=ip["size"], border_ratio=ip["border_ratio"], encoder_size=image_size).save_pretrained(
        os.path.join(output_dir, "image_processor"))
    FlowMatchEulerScheduler(timestep_scale=float(cfg["scheduler"]["params"]["num_train_timesteps"])).save_pretrained(
        os.path.join(output_dir, "scheduler"))
    for name in os.listdir(src):
        if name.upper().startswith("LICENSE"):
            with open(os.path.join(src, name), "rb") as f_in, open(os.path.join(output_dir, "LICENSE"), "wb") as f_out:
                f_out.write(f_in.read())
    write_index(output_dir, "Hunyuan3DPipeline", REPO_ID, {
        "image_processor": ["sculptors", "Hunyuan3DImageProcessor"],
        "image_encoder": ["transformers", "Dinov2Model"],
        "transformer": ["sculptors", "Hunyuan3DTransformer"],
        "vae": ["sculptors", "Hunyuan3DShapeVAE"],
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
    folder = convert_hunyuan3d(args.source, args.output, revision=args.revision, cache_dir=args.cache_dir)
    print("wrote", folder)


if __name__ == "__main__":
    main()
