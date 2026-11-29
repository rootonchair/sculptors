"""TRELLIS.2 against fixtures written by the original code (tests/parity/make_trellis2_fixtures.py).

Run with ``pytest -m parity``. Skipped when the fixtures or the weights are not on this machine.
So far the structure stage: image -> occupied voxels.
"""

import json
import os

import PIL.Image
import pytest
import torch
from safetensors.torch import load_file, load_model

import sculptors as sc

pytestmark = pytest.mark.parity
FIXTURES = os.path.expanduser(os.environ.get("SCULPTORS_TRELLIS2_PARITY_DIR", "~/.cache/sculptors/parity/trellis2"))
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
    from huggingface_hub import hf_hub_download
    from sculptors.models.transformer_trellis2 import Trellis2FlowTransformer
    from sculptors.models.vae_trellis2 import Trellis2StructureDecoder
    from sculptors.pipelines.trellis2 import Trellis2ImageProcessor, Trellis2Pipeline

    try:  # the original files, until the converter for the whole pipeline exists
        transformers = pytest.importorskip("transformers")
        flow_file = hf_hub_download(meta["repo"], "ckpts/ss_flow_img_dit_1_3B_64_bf16.safetensors", local_files_only=True)
        decoder_file = hf_hub_download("microsoft/TRELLIS-image-large", "ckpts/ss_dec_conv3d_16l8_fp16.safetensors", local_files_only=True)
        encoder = transformers.DINOv3ViTModel.from_pretrained(meta["image_encoder"], local_files_only=True).eval()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"TRELLIS.2 weights not available locally: {e}")
    flow, decoder = Trellis2FlowTransformer(), Trellis2StructureDecoder()
    load_model(flow, flow_file)
    load_model(decoder, decoder_file)
    pipe = Trellis2Pipeline(Trellis2ImageProcessor(), encoder, flow.float().eval(), decoder.float().eval(),
                            sc.FlowMatchEulerSampler(timestep_scale=1000.0))
    return pipe.to(meta["device"])


@pytest.fixture(scope="module", params=CASES)
def case(request):
    return request.param, load_file(os.path.join(FIXTURES, f"structure_{request.param}.safetensors"))


def test_preprocessing(pipe, case):
    i, _ = case
    ours = pipe.processor.prepare(PIL.Image.open(os.path.join(FIXTURES, f"input_{i}.png")))
    assert ours.tobytes() == PIL.Image.open(os.path.join(FIXTURES, f"prepared_{i}.png")).tobytes()


def test_image_tokens(pipe, case):
    i, ref = case
    tokens = pipe.encode_image(PIL.Image.open(os.path.join(FIXTURES, f"input_{i}.png")), 512)
    assert rel(tokens, ref["cond_512"]) < 1e-3


@torch.no_grad()
def test_structure_flow_call(pipe, case, meta):
    _, ref = case
    r = pipe.structure_flow.resolution
    g = torch.arange(r)
    coords = torch.stack(torch.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    out = pipe.structure_flow(ref["noise"].flatten(2).transpose(1, 2).to(pipe.device), torch.tensor(meta["timestep"]),
                              ref["cond_512"].to(pipe.device), coords)
    assert rel(out.transpose(1, 2).reshape(ref["flow_out"].shape), ref["flow_out"]) < 1e-3


@torch.no_grad()
def test_structure_decoder(pipe, case):
    _, ref = case
    logits = pipe.structure_decoder(ref["latents"].to(pipe.device)).cpu()
    assert rel(logits, ref["occupancy_logits"]) < 1e-3
    assert ((logits > 0) == (ref["occupancy_logits"] > 0)).float().mean() > 0.9999


def test_structure_from_image(pipe, case, meta):
    """Image and stored noise in, occupied voxels out: preprocessing, encoder, guidance, sampler and decoder together."""
    i, ref = case
    early = {}

    def grab(p, step, t, kwargs):
        if step == meta["early_steps"] - 1:
            early["latents"] = kwargs["latents"].clone()

    params = meta["structure_sampler"]
    cond = pipe.encode_image(PIL.Image.open(os.path.join(FIXTURES, f"input_{i}.png")), 512)
    coords, latents = pipe.sample_structure(
        cond, 32, num_inference_steps=params["steps"], guidance_scale=params["guidance_strength"],
        guidance_rescale=params["guidance_rescale"], guidance_interval=params["guidance_interval"], shift=params["rescale_t"],
        latents=ref["noise"], callback_on_step_end=grab)
    assert rel(early["latents"].transpose(1, 2).reshape(ref["latents_early"].shape), ref["latents_early"]) < 1e-4
    ours = {tuple(c) for c in coords.cpu().tolist()}
    theirs = {tuple(c) for c in ref["coords_32"][:, 1:].tolist()}
    assert len(ours & theirs) / len(ours | theirs) > 0.98
