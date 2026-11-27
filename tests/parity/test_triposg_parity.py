"""TripoSG against fixtures written by the original code (tests/parity/make_triposg_fixtures.py).

Run with ``pytest -m parity``. Skipped when the fixtures or the weights are not on this machine.
Each stage is compared on its own, fed with the original's output of the stage before, and the
sampling loop is also run end to end from the input image and the stored noise.
"""

import json
import os

import PIL.Image
import pytest
import torch
from safetensors.torch import load_file

import sculptors as sc

pytestmark = pytest.mark.parity
FIXTURES = os.path.expanduser(os.environ.get("SCULPTORS_PARITY_DIR", "~/.cache/sculptors/parity/triposg"))
CASES = range(5)


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float().cpu(), b.float().cpu()
    return float((a - b).norm() / b.norm())


@pytest.fixture(scope="module")
def meta():
    path = os.path.join(FIXTURES, "meta.json")
    if not os.path.isfile(path):
        pytest.skip(f"no fixtures in {FIXTURES}")
    with open(path) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def pipe(meta):
    try:
        pipe = sc.Pipeline.from_pretrained("VAST-AI/TripoSG", local_files_only=True)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"TripoSG weights not available locally: {e}")
    return pipe.to(meta["device"])


@pytest.fixture(scope="module", params=CASES)
def case(request):
    return request.param, load_file(os.path.join(FIXTURES, f"case_{request.param}.safetensors"))


def test_preprocessing(pipe, case):
    i, ref = case
    pixels = pipe.processor(images=PIL.Image.open(os.path.join(FIXTURES, f"input_{i}.png"))).pixel_values
    diff = (pixels - ref["pixel_values"]).abs()
    # One 8-bit level at most, on a few pixels: the original composites in float on the GPU before truncating.
    assert diff.max() < 1.01 / 255 / 0.224 and (diff > 1e-4).float().mean() < 0.01


@torch.no_grad()
def test_image_tokens(pipe, case):
    _, ref = case
    tokens = pipe.image_encoder(ref["pixel_values"].to(pipe.device)).last_hidden_state
    assert rel(tokens, ref["image_embeds"]) < 1e-3


@torch.no_grad()
def test_transformer_call(pipe, case, meta):
    _, ref = case
    out = pipe.transformer(ref["noise"].to(pipe.device), torch.tensor(meta["dit_timestep"], device=pipe.device),
                           ref["image_embeds"].to(pipe.device))
    assert rel(out, ref["dit_out"]) < 1e-3


@torch.no_grad()
def test_vae_field(pipe, case):
    _, ref = case
    field = pipe.vae.decode(ref["latents"].to(pipe.device), ref["points"])
    assert rel(field, ref["logits"]) < 1e-3
    assert ((field.cpu() > 0) == (ref["logits"] > 0)).float().mean() > 0.9995


def test_sampling_from_image(pipe, case, meta):
    """Image and stored noise in, latents out: preprocessing, encoder, guidance and sampler together.

    Compared tightly after the first steps. Sampling amplifies rounding differences (a 1e-6 change of
    the noise grows to a few percent over 10 steps), so the end of the loop is compared by the shape
    it decodes to, not value by value.
    """
    i, ref = case
    early = {}

    def grab(p, step, t, kwargs):
        if step == meta["early_steps"] - 1:
            early["latents"] = kwargs["latents"].clone()

    latents = pipe(image=PIL.Image.open(os.path.join(FIXTURES, f"input_{i}.png")), latents=ref["noise"],
                   num_inference_steps=meta["steps"], guidance_scale=meta["guidance_scale"], output_type="latent",
                   callback_on_step_end=grab).latents
    assert rel(early["latents"], ref["latents_early"]) < 1e-4
    with torch.no_grad():
        field = pipe.vae.decode(latents, ref["points"]).cpu()
    assert ((field > 0) == (ref["logits"] > 0)).float().mean() > 0.98
