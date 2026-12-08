"""Convert the original ``TencentARC/Pixal3D`` repository to a sculptors pipeline folder.

    python scripts/convert_pixal3d_to_sculptors.py --output ./Pixal3D

The repo has the layout of ``microsoft/TRELLIS.2-4B`` and the weight files are reused as they are. Two things
come from elsewhere: DINOv3 (a gated repo, as for TRELLIS.2) and the NAF feature upsampler, whose checkpoint
is a release file of https://github.com/valeoai/NAF (Apache-2.0) and is rewritten as safetensors.
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.request
from typing import Optional

import torch
from conversion_utils import start_conversion, write_index
from convert_trellis2_to_sculptors import MODELS, convert_components

from sculptors.models import NAFUpsampler
from sculptors.pipelines.pixal3d import Pixal3DImageProcessor
from sculptors.utils.hub_utils import resolve_repo

REPO_ID = "TencentARC/Pixal3D"
NAF_URL = "https://github.com/valeoai/NAF/releases/download/model/naf_release.pth"


def convert_naf(output_dir: str, checkpoint: Optional[str] = None) -> None:
    """Write the NAF upsampler to ``output_dir`` from its original ``.pth`` (downloaded when no path is given)."""
    os.makedirs(output_dir, exist_ok=True)
    if checkpoint is None:
        checkpoint = os.path.join(output_dir, "naf_release.pth")
        urllib.request.urlretrieve(NAF_URL, checkpoint + ".part")
        os.replace(checkpoint + ".part", checkpoint)
    model = NAFUpsampler()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    model.save_pretrained(output_dir)
    if os.path.dirname(os.path.abspath(checkpoint)) == os.path.abspath(output_dir):
        os.remove(checkpoint)


def convert_pixal3d(source: str, output_dir: str, naf_checkpoint: Optional[str] = None, link_encoder: bool = False,
                    **hub_kwargs) -> str:
    """Convert an original Pixal3D repo (Hub id or local folder) into ``output_dir`` and return it.

    ``naf_checkpoint``: a local copy of NAF's ``naf_release.pth``, for machines without access to GitHub.
    ``link_encoder``: leave DINOv3 out and name its repo in the index (for a folder that will be published)."""
    start_conversion(output_dir)
    src = resolve_repo(source, allow_patterns=["pipeline.json", "ckpts/*"], **hub_kwargs)
    with open(os.path.join(src, "pipeline.json")) as f:
        args = json.load(f)["args"]
    models = {name: entry for name, entry in MODELS.items() if entry[0] in args["models"]}
    components = convert_components(args, src, output_dir, models, link_encoder, **hub_kwargs)
    convert_naf(os.path.join(output_dir, "feature_upsampler"), naf_checkpoint)
    Pixal3DImageProcessor().save_pretrained(os.path.join(output_dir, "image_processor"))
    write_index(output_dir, "Pixal3DPipeline", REPO_ID,
                {"image_processor": ["sculptors", "Pixal3DImageProcessor"], **components,
                 "feature_upsampler": ["sculptors", "NAFUpsampler"], "background_remover": None})
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", default=REPO_ID, help="the original repository: a Hub id or a local folder")
    parser.add_argument("--output", required=True, help="the folder to write the sculptors pipeline to")
    parser.add_argument("--revision", default=None, help="a branch, tag or commit of the original repository")
    parser.add_argument("--cache_dir", default=None, help="where Hub downloads are cached")
    parser.add_argument("--naf_checkpoint", default=None, help="a local copy of NAF's naf_release.pth, for machines without access to GitHub")
    parser.add_argument("--link_encoder", action="store_true",
                        help="leave the gated DINOv3 encoder out and name its repository in the index: for a folder that will be published")
    args = parser.parse_args()
    folder = convert_pixal3d(args.source, args.output, naf_checkpoint=args.naf_checkpoint, link_encoder=args.link_encoder,
                             revision=args.revision, cache_dir=args.cache_dir)
    print("wrote", folder)


if __name__ == "__main__":
    main()
