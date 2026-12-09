"""Convert the original ``speridlabs/idol`` repository to a sculptors pipeline folder.

    python scripts/convert_idol_to_sculptors.py --output ./IDOL

The original ships ``config.json`` and one safetensors file per network: ``denoiser`` (the flow transformer),
``decoder`` (the octree decoder), ``decoder_gs`` (the Gaussian decoder) and ``birefnet``. The three IDOL networks
keep their parameter names; their files are written unchanged under ``transformer``, ``octree_decoder`` and
``gaussian_decoder``.

The image encoders come from elsewhere, as in the original:

- DINOv3 ViT-H+/16 is gated (``facebook/dinov3-vith16plus-pretrain-lvd1689m``); the index names that repository,
  and it is downloaded with the user's own access when the pipeline loads.
- The FLUX.2 VAE named by the original (``black-forest-labs/FLUX.2-dev``, gated) is the same network as the VAE of
  ``black-forest-labs/FLUX.2-klein-4B`` (Apache-2.0): the klein file is the dev file in bfloat16, tensor for tensor,
  and IDOL runs the VAE in bfloat16. Its encoder is written from the klein file, so the folder needs no gated
  access for it.
- BiRefNet: ``birefnet.safetensors`` is the original ``ZhengPeng7/BiRefNet`` model, tensor for tensor (without
  its training-only heads); the index names that repository, as the other pipelines' examples do.

The IDOL weights are Apache-2.0; its licence is copied into the folder.
"""

from __future__ import annotations

import argparse
import json
import os

import torch
from conversion_utils import start_conversion, write_index, write_model_config
from safetensors.torch import load_file, save_file

from sculptors.models import AutoencoderKLFlux2Encoder, IdolGaussianDecoder, IdolOctreeDecoder, IdolTransformer
from sculptors.pipelines.idol import IdolImageProcessor
from sculptors.schedulers import FlowMatchEulerScheduler
from sculptors.utils.hub_utils import resolve_repo

REPO_ID = "speridlabs/idol"
DINOV3_REPO = "facebook/dinov3-vith16plus-pretrain-lvd1689m"
VAE_REPO = "black-forest-labs/FLUX.2-klein-4B"  # the FLUX.2-dev VAE in bfloat16, under Apache-2.0
BIREFNET_REPO = "ZhengPeng7/BiRefNet"
SHIFT = 3.0  # the original's rescale_t
NETWORKS = {  # original file -> (sculptors component, class, original config key)
    "denoiser": ("transformer", IdolTransformer, "denoiser"),
    "decoder": ("octree_decoder", IdolOctreeDecoder, "decoder"),
    "decoder_gs": ("gaussian_decoder", IdolGaussianDecoder, "decoder_gs"),
}


def _check(name: str, model: torch.nn.Module, state: dict) -> None:
    expected = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    found = {k: tuple(v.shape) for k, v in state.items()}
    if expected != found:
        missing, unexpected = sorted(set(expected) - set(found)), sorted(set(found) - set(expected))
        wrong = sorted(k for k in set(expected) & set(found) if expected[k] != found[k])
        raise ValueError(f"{name}: missing {missing[:5]}, unexpected {unexpected[:5]}, wrong shapes {wrong[:5]}")


def convert_idol(source: str, output_dir: str, vae_source: str = VAE_REPO, **hub_kwargs) -> str:
    """Convert the original IDOL repo (Hub id or local folder) into ``output_dir`` and return it."""
    src = resolve_repo(source, allow_patterns=["config.json", *(f"{n}.safetensors" for n in NETWORKS), "LICENSE*"], **hub_kwargs)
    with open(os.path.join(src, "config.json")) as f:
        cfg = json.load(f)
    encoders = cfg.get("image_encoders", {})
    if encoders.get("dinov3") != DINOV3_REPO or encoders.get("flux2_vae") != "black-forest-labs/FLUX.2-dev":
        raise ValueError(f"unexpected image encoders {encoders}: this converter knows DINOv3 ViT-H+/16 and the FLUX.2-dev VAE")
    if cfg.get("max_voxel_level", 8) != 8:
        raise ValueError("only max_voxel_level 8 is supported")
    start_conversion(output_dir)
    for original, (name, cls, key) in NETWORKS.items():
        if cfg[key]["name"] != {"transformer": "LatentSeqMMFlowModel", "octree_decoder": "OctreeProbabilityFixedlenDecoder",
                                "gaussian_decoder": "GaussianFixedlenDecoder"}[name]:
            raise ValueError(f"{key}: unexpected network {cfg[key]['name']}")
        config = {**cfg[key]["args"], "torso_dtype": "float16"}  # the original's blocks run in float16
        with torch.device("meta"):
            model = cls(**config)
        state = load_file(os.path.join(src, f"{original}.safetensors"))
        _check(name, model, state)
        write_model_config(os.path.join(output_dir, name), cls.__name__, config)
        save_file({k: v.contiguous() for k, v in state.items()}, os.path.join(output_dir, name, "model.safetensors"))

    # the FLUX.2 VAE's encoder, in the bfloat16 IDOL runs it in
    vae_dir = resolve_repo(vae_source, allow_patterns=["vae/config.json", "vae/diffusion_pytorch_model.safetensors"])
    with open(os.path.join(vae_dir, "vae", "config.json")) as f:
        vcfg = json.load(f)
    config = {k: vcfg[k] for k in ("in_channels", "latent_channels", "block_out_channels", "layers_per_block", "norm_num_groups",
                                   "mid_block_add_attention", "patch_size", "batch_norm_eps")}
    if not (vcfg.get("use_quant_conv", True) and len(set(vcfg["down_block_types"])) == 1 and vcfg["down_block_types"][0] == "DownEncoderBlock2D"):
        raise ValueError("unexpected FLUX.2 VAE layout")
    config["torso_dtype"] = "bfloat16"
    state = {k: v.to(torch.bfloat16) if v.is_floating_point() else v
             for k, v in load_file(os.path.join(vae_dir, "vae", "diffusion_pytorch_model.safetensors")).items()
             if not k.startswith(("decoder.", "post_quant_conv."))}
    with torch.device("meta"):
        _check("vae", AutoencoderKLFlux2Encoder(**config), state)
    write_model_config(os.path.join(output_dir, "vae"), "AutoencoderKLFlux2Encoder", config)
    save_file({k: v.contiguous() for k, v in state.items()}, os.path.join(output_dir, "vae", "model.safetensors"))

    IdolImageProcessor(size=cfg["image_size"], crop_margin=1.2).save_pretrained(os.path.join(output_dir, "image_processor"))
    FlowMatchEulerScheduler(shift=SHIFT, timestep_scale=1000.0).save_pretrained(os.path.join(output_dir, "scheduler"))
    for name in os.listdir(src):
        if name.upper().startswith("LICENSE"):
            with open(os.path.join(src, name), "rb") as f_in, open(os.path.join(output_dir, "LICENSE"), "wb") as f_out:
                f_out.write(f_in.read())
    write_index(output_dir, "IdolPipeline", REPO_ID, {
        "image_processor": ["sculptors", "IdolImageProcessor"],
        "image_encoder": ["transformers", "DINOv3ViTModel", DINOV3_REPO],  # gated: loaded with the user's access
        "vae": ["sculptors", "AutoencoderKLFlux2Encoder"],
        "transformer": ["sculptors", "IdolTransformer"],
        "octree_decoder": ["sculptors", "IdolOctreeDecoder"],
        "gaussian_decoder": ["sculptors", "IdolGaussianDecoder"],
        "scheduler": ["sculptors", "FlowMatchEulerScheduler"],
        "background_remover": ["sculptors", "BiRefNet", BIREFNET_REPO],
    }, dtype="bfloat16")  # the dtype of DINOv3, the component without a config of ours
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", default=REPO_ID, help="the original repository: a Hub id or a local folder")
    parser.add_argument("--vae_source", default=VAE_REPO, help="a repository with the FLUX.2 VAE in vae/")
    parser.add_argument("--output", required=True, help="the folder to write the sculptors pipeline to")
    parser.add_argument("--revision", default=None, help="a branch, tag or commit of the original repository")
    parser.add_argument("--cache_dir", default=None, help="where Hub downloads are cached")
    args = parser.parse_args()
    folder = convert_idol(args.source, args.output, args.vae_source, revision=args.revision, cache_dir=args.cache_dir)
    print("wrote", folder)


if __name__ == "__main__":
    main()
