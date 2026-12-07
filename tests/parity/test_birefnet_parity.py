"""BiRefNet against fixtures written by the original code (tests/parity/make_birefnet_fixtures.py).

Run with ``pytest -m parity``. Skipped when the fixtures or the weights are not on this machine.
"""

import json
import os

import numpy as np
import PIL.Image
import pytest
import torch
from safetensors.torch import load_file

import sculptors as sc

pytestmark = pytest.mark.parity
FIXTURES = os.path.expanduser(os.environ.get("SCULPTORS_BIREFNET_PARITY_DIR", "~/.cache/sculptors/parity/birefnet"))
CASES = range(5)


@pytest.fixture(scope="module")
def model():
    path = os.path.join(FIXTURES, "meta.json")
    if not os.path.isfile(path):
        pytest.skip(f"no fixtures in {FIXTURES}")
    with open(path) as f:
        meta = json.load(f)
    try:
        model = sc.BiRefNet.from_pretrained(meta["repo"], revision=meta["revision"], local_files_only=True)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"BiRefNet weights not available locally: {e}")
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    return model.to(device)


@pytest.mark.parametrize("i", CASES)
def test_network(model, i):
    """Same preprocessed pixels in, same logits out."""
    ref = load_file(os.path.join(FIXTURES, f"case_{i}.safetensors"))
    with torch.no_grad():
        logits = model(ref["pixel_values"].to(model.device)).logits.float().cpu()
    assert float((logits - ref["logits"]).norm() / ref["logits"].norm()) < 1e-3
    assert ((logits > 0) == (ref["logits"] > 0)).float().mean() > 0.9999


@pytest.mark.parametrize("i", CASES)
def test_mask_from_image(model, i):
    """Image in, mask out at the image's size, against the original usage example (PIL resizes on both ends)."""
    image = PIL.Image.open(os.path.join(FIXTURES, f"input_{i}.png"))
    mask = model.predict_masks([sc.ImageProcessor.to_tensor(image)[0]])[0] > 0.5
    ref = torch.as_tensor(np.array(PIL.Image.open(os.path.join(FIXTURES, f"mask_{i}.png")))) > 127
    assert mask.shape == ref.shape
    assert float((mask & ref).sum() / (mask | ref).sum()) > 0.995
