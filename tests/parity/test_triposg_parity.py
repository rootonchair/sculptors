"""TripoSG against fixtures written by the original code (tests/parity/make_triposg_fixtures.py).

Run with ``pytest -m parity``. Skipped when the fixtures or the weights are not on this machine.
Each stage is compared on its own, fed with the original's output of the stage before, and the
sampling loop is also run end to end from the input image and the stored noise.

Tolerances depend on the device. On MPS float32 both implementations round the same way and agree
to 1e-6. On CUDA the original does not reproduce itself: two float32 calls of its transformer on the
same input differ by 0.4%, and float32 differs from float64 by 2% (measured on an RTX PRO 6000, where
this port and the original agree exactly in float64). The CUDA tolerances are that noise, not slack.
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
PIPELINE = os.environ.get("SCULPTORS_TRIPOSG_PIPELINE", "sculptors-community/TripoSG")  # a converted pipeline: a Hub id or a folder written by the conversion script
#        one transformer call, VAE field, VAE field signs, latents after 3 steps, final shape signs
TOLERANCES = {"cuda": (2e-2, 5e-2, 0.999, 5e-3, 0.95), "default": (1e-3, 1e-3, 0.9995, 1e-4, 0.98)}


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
        # the precision the fixtures were made in; without it the default would be the authors' float16
        pipe = sc.Pipeline.from_pretrained(PIPELINE, dtype=getattr(torch, meta.get("dtype", "float32")))
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"TripoSG weights not available locally: {e}")
    return pipe.to(meta["device"])


@pytest.fixture(scope="module")
def tol(meta):
    return TOLERANCES.get(meta["device"].split(":")[0], TOLERANCES["default"])


@pytest.fixture(scope="module", params=CASES)
def case(request):
    return request.param, load_file(os.path.join(FIXTURES, f"case_{request.param}.safetensors"))


def test_preprocessing(pipe, case):
    i, ref = case
    pixels = pipe.image_processor(images=PIL.Image.open(os.path.join(FIXTURES, f"input_{i}.png"))).pixel_values
    diff = (pixels - ref["pixel_values"]).abs()
    # One 8-bit level at most, on a few pixels: the original composites in float on the GPU before truncating.
    assert diff.max() < 1.01 / 255 / 0.224 and (diff > 1e-4).float().mean() < 0.01


@torch.no_grad()
def test_image_tokens(pipe, case):
    _, ref = case
    tokens = pipe.image_encoder(ref["pixel_values"].to(pipe.device)).last_hidden_state
    assert rel(tokens, ref["image_embeds"]) < 1e-3


@torch.no_grad()
def test_transformer_call(pipe, case, meta, tol):
    _, ref = case
    device, dtype = pipe.device, pipe.transformer.dtype  # the inputs in the precision the model was loaded in
    out = pipe.transformer(ref["noise"].to(device, dtype), torch.tensor(meta["dit_timestep"], device=device, dtype=dtype),
                           ref["image_embeds"].to(device, dtype)).sample
    assert rel(out, ref["dit_out"]) < tol[0]


@torch.no_grad()
def test_vae_field(pipe, case, tol):
    _, ref = case
    field = pipe.vae.decode(ref["latents"].to(pipe.device, pipe.vae.dtype), ref["points"]).sample
    assert rel(field, ref["logits"]) < tol[1]
    assert ((field.cpu() > 0) == (ref["logits"] > 0)).float().mean() > tol[2]


def test_sampling_from_image(pipe, case, meta, tol):
    """Image and stored noise in, latents out: preprocessing, encoder, guidance and scheduler together.

    Compared tightly after the first steps. Sampling amplifies rounding differences (a 1e-6 change of
    the noise grows to a few percent over 10 steps), so the end of the loop is compared by the shape
    it decodes to, not value by value.
    """
    i, ref = case
    early = {}

    def grab(p, stage, step, t, kwargs):
        if step == meta["early_steps"] - 1:
            early["latents"] = kwargs["latents"].clone()

    latents = pipe(image=PIL.Image.open(os.path.join(FIXTURES, f"input_{i}.png")), latents=ref["noise"],
                   num_inference_steps=meta["steps"], guidance_scale=meta["guidance_scale"], output_type="latent",
                   callback_on_step_end=grab).latents
    assert rel(early["latents"], ref["latents_early"]) < tol[3]
    with torch.no_grad():
        field = pipe.vae.decode(latents, ref["points"]).sample.cpu()
    assert ((field > 0) == (ref["logits"] > 0)).float().mean() > tol[4]
