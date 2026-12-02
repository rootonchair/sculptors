"""Converter: the original ``TencentARC/Pixal3D`` repo -> a sculptors pipeline folder.

The repo has the layout of ``microsoft/TRELLIS.2-4B`` and the weight files are reused as they are. Two things
come from elsewhere: DINOv3 (a gated repo, as for TRELLIS.2) and the NAF feature upsampler, whose checkpoint
is a release file of https://github.com/valeoai/NAF (Apache-2.0) and is rewritten as safetensors.
"""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Optional

from ..utils.hub_utils import INDEX_NAME, library_version, resolve_repo
from . import converted_cache_dir, register_converter
from .trellis2 import _MODELS, _convert_components

REPO_ID = "TencentARC/Pixal3D"
NAF_URL = "https://github.com/valeoai/NAF/releases/download/model/naf_release.pth"


def convert_naf(output_dir: str, checkpoint: Optional[str] = None) -> None:
    """Write the NAF upsampler to ``output_dir`` from its original ``.pth`` (downloaded when no path is given)."""
    import torch

    from ..models import NAFUpsampler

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


def convert_pixal3d(source: str = REPO_ID, output_dir: Optional[str] = None, naf_checkpoint: Optional[str] = None,
                    link_encoder: bool = False, **hub_kwargs) -> str:
    """Convert an original Pixal3D repo (Hub id or local folder) and return the sculptors pipeline folder.

    ``naf_checkpoint``: a local copy of NAF's ``naf_release.pth``, for machines without access to GitHub.
    ``link_encoder``: leave DINOv3 out and name its repo in the index (for a folder that will be published)."""
    from ..pipelines.trellis2 import Trellis2ImageProcessor

    output_dir = output_dir or converted_cache_dir(REPO_ID)
    if os.path.isfile(os.path.join(output_dir, INDEX_NAME)):
        with open(os.path.join(output_dir, "structure_flow", "config.json")) as f:
            if "stored_phases" in json.load(f):  # folders converted before the key existed are written again
                return output_dir
    src = resolve_repo(source, allow_patterns=["pipeline.json", "ckpts/*"], **hub_kwargs)
    with open(os.path.join(src, "pipeline.json")) as f:
        args = json.load(f)["args"]
    models = {name: entry for name, entry in _MODELS.items() if entry[0] in args["models"]}
    components = _convert_components(args, src, output_dir, models, link_encoder, **hub_kwargs)
    convert_naf(os.path.join(output_dir, "feature_upsampler"), naf_checkpoint)
    Trellis2ImageProcessor(crop_scale=1.1).save_pretrained(os.path.join(output_dir, "processor"))
    index = {
        "_class_name": "Pixal3DPipeline",
        "_sculptors_version": library_version(),
        "_converted_from": REPO_ID,
        "components": {"processor": ["sculptors", "Trellis2ImageProcessor"], **components,
                       "feature_upsampler": ["sculptors", "NAFUpsampler"], "background_remover": None},
    }
    with open(os.path.join(output_dir, INDEX_NAME), "w") as f:  # written last: its presence marks a finished conversion
        json.dump(index, f, indent=2)
    return output_dir


@register_converter(REPO_ID)
def _convert(repo_id: str, **hub_kwargs) -> str:
    return convert_pixal3d(repo_id, **hub_kwargs)
