"""Convert the original ``lihcxr/TriFlow`` repository to a sculptors pipeline folder.

    python scripts/convert_triflow_to_sculptors.py --output ./TriFlow

The original repository holds only the three weight files; their configs are the Hydra files of the code
repository (https://github.com/DerKleineLi/triflow, ``configs/trellis_slatflow_latent_512.yaml``), copied below.
Before writing anything, the script checks that every weight of every file has the name and the shape the
configs give. The sculptors models keep the original parameter names, so the weight files are reused as they are
(hard-linked when possible, copied otherwise).

The weights are released under the Automotive Development Public Non-Commercial License (ADPNCL) v1.0.
"""

from __future__ import annotations

import argparse
import json
import os
import struct

import torch
from conversion_utils import place, start_conversion, write_index, write_model_config

from sculptors.models import Direct3DS2SparseVAE, TriFlowTransformer
from sculptors.schedulers import FlowMatchEulerScheduler
from sculptors.utils.hub_utils import resolve_repo

REPO_ID = "lihcxr/TriFlow"

# component -> (original file, sculptors class, config). The VAEs are the original's ``Direct3ds2SparseVAE``
# with ``use_nvv_encoder`` and ``use_nvv_decoder`` set, ``attn_mode="swin"`` and ``window_size=8``.
_COMPONENTS = {
    "sdf_vae": ("sdf_vae.safetensors", Direct3DS2SparseVAE, dict(
        in_channels=1, out_channels=1, latent_channels=16, resolution=64,
        encoder_channels=512, encoder_blocks=4, encoder_heads=8, encoder_channel_down_factors=[4, 8, 16],
        decoder_channels=512, decoder_blocks=4, decoder_heads=8, decoder_channel_down_factors=[4, 8, 16],
        out_activation="tanh")),
    "nvf_vae": ("nvv_vae.safetensors", Direct3DS2SparseVAE, dict(
        in_channels=14, out_channels=4, latent_channels=16, resolution=64,
        encoder_channels=512, encoder_blocks=4, encoder_heads=8, encoder_channel_down_factors=[4, 8, 16],
        decoder_channels=1024, decoder_blocks=4, decoder_heads=8, decoder_channel_down_factors=[2, 4, 4],
        out_activation="tanh")),
    "transformer": ("flow_model.safetensors", TriFlowTransformer, dict(
        resolution=64, in_channels=16, out_channels=16, model_channels=768, cond_channels=768, num_blocks=12,
        num_heads=12, mlp_ratio=4.0, patch_size=2, num_io_res_blocks=2, io_block_channels=[128], qk_rms_norm=True,
        qk_rms_norm_cross=False, shape_latent_channels=16, max_face_count=1e6)),
}


def _header(path: str) -> dict:
    """Names, dtypes and shapes of a safetensors file, read from its header."""
    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(size))
    header.pop("__metadata__", None)
    return header


def _check(path: str, cls, config: dict) -> None:
    """Raise unless the file holds exactly the parameters of ``cls(**config)``, with their shapes, in float32."""
    with torch.device("meta"):
        expected = {k: tuple(v.shape) for k, v in cls(**config).state_dict().items()}
    found = {k: tuple(v["shape"]) for k, v in _header(path).items()}
    missing, unexpected = sorted(set(expected) - set(found)), sorted(set(found) - set(expected))
    wrong = sorted(k for k in set(expected) & set(found) if expected[k] != found[k])
    dtypes = {v["dtype"] for v in _header(path).values()}
    if missing or unexpected or wrong or dtypes != {"F32"}:
        raise ValueError(f"{os.path.basename(path)} does not match the {cls.__name__} config: missing {missing[:5]}, "
                         f"unexpected {unexpected[:5]}, wrong shapes {wrong[:5]}, dtypes {sorted(dtypes)}")


def convert_triflow(source: str, output_dir: str, **hub_kwargs) -> str:
    """Convert the original TriFlow repo (Hub id or local folder) into ``output_dir`` and return it."""
    src = resolve_repo(source, allow_patterns=[file for file, _, _ in _COMPONENTS.values()], **hub_kwargs)
    for file, cls, config in _COMPONENTS.values():
        _check(os.path.join(src, file), cls, config)

    start_conversion(output_dir)
    index = {}
    for name, (file, cls, config) in _COMPONENTS.items():
        write_model_config(os.path.join(output_dir, name), cls.__name__, config)
        place(os.path.join(src, file), os.path.join(output_dir, name, "model.safetensors"))
        index[name] = ["sculptors", cls.__name__]
    # TRELLIS's Euler sampler, 50 steps without a timestep shift; the model takes t * 1000.
    FlowMatchEulerScheduler(timestep_scale=1000.0).save_pretrained(os.path.join(output_dir, "scheduler"))
    write_index(output_dir, "TriFlowPipeline", REPO_ID, {**index, "scheduler": ["sculptors", "FlowMatchEulerScheduler"]})
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", default=REPO_ID, help="the original repository: a Hub id or a local folder")
    parser.add_argument("--output", required=True, help="the folder to write the sculptors pipeline to")
    parser.add_argument("--revision", default=None, help="a branch, tag or commit of the original repository")
    parser.add_argument("--cache_dir", default=None, help="where Hub downloads are cached")
    args = parser.parse_args()
    folder = convert_triflow(args.source, args.output, revision=args.revision, cache_dir=args.cache_dir)
    print("wrote", folder)


if __name__ == "__main__":
    main()
