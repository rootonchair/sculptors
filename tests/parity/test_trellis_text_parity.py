"""TRELLIS text-to-3D against fixtures written by the original code (tests/parity/make_trellis_text_fixtures.py).

Run with ``pytest -m parity``. Skipped when the fixtures or the weights are not on this machine.
Each stage is compared on its own, fed with the original's output of the stage before, and the pipeline is also
run end to end from the prompt and the stored noise.

The tolerances depend on the precision of the fixtures (``--dtype`` of the fixture script), measured on an
RTX PRO 6000. In the released precision (``native``, float16 blocks) the GPU is nearly deterministic: the text
tokens, the structure model, its whole sampling and the voxels equal the original's exactly, the latent model
differs by 0.07% where two of its own calls differ by 0.05%, and the decoder by 0.26%. In float32 the same GPU is
not deterministic: one call of a flow model differs from the same call repeated by 2%, a sampling amplifies
that, and the original's own two ways of running a prompt end 5% apart in face count; the float32 tolerances are
that noise. The decoder and the extraction are deterministic there and match to 2e-4 and exactly.
"""

import json
import os

import pytest
import torch
from safetensors.torch import load_file

import sculptors as sc

pytestmark = pytest.mark.parity
FIXTURES = os.path.expanduser(os.environ.get("SCULPTORS_TRELLIS_TEXT_PARITY_DIR", "~/.cache/sculptors/parity/trellis_text"))
CASES = range(3)
PIPELINE = os.environ.get("SCULPTORS_TRELLIS_TEXT_PIPELINE", "sculptors-community/TRELLIS-text-xlarge")  # a converted pipeline: a Hub id or a folder written by the conversion script
TOLERANCES = {
    # one flow call; latents after 3 steps; the structure latent and the structured latent at the end of their
    # samplings; voxel IoU; decoder features; share of field signs the decoder agrees on; face count from the prompt
    "native": dict(call=5e-3, early=1e-3, structure=1e-3, latent=1e-2, iou=0.999, decoded=1e-2, signs=0.998, faces=2e-3),
    "float32": dict(call=5e-2, early=2e-3, structure=0.6, latent=5e-2, iou=0.85, decoded=1e-2, signs=0.999, faces=0.15),
}


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float().cpu(), b.float().cpu()
    return float((a - b).norm() / b.norm())


def keys(coords: torch.Tensor, resolution: int) -> torch.Tensor:
    c = coords.long().cpu()[:, -3:]
    return (c[:, 0] * resolution + c[:, 1]) * resolution + c[:, 2]


def iou(a: torch.Tensor, b: torch.Tensor, resolution: int) -> float:
    a, b = set(keys(a, resolution).tolist()), set(keys(b, resolution).tolist())
    return len(a & b) / max(1, len(a | b))


@pytest.fixture(scope="module")
def meta():
    path = os.path.join(FIXTURES, "meta.json")
    if not os.path.isfile(path):
        pytest.skip(f"no fixtures in {FIXTURES}")
    with open(path) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def pipe(meta):
    try:  # "auto" is the released precision; float32 fixtures were written from models cast up
        pipe = sc.Pipeline.from_pretrained(PIPELINE, dtype="auto" if meta["dtype"] == "native" else torch.float32)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"TRELLIS text weights not available: {e}")
    return pipe.to(meta["device"])


@pytest.fixture(scope="module")
def tol(meta):
    return TOLERANCES[meta["dtype"]]


@pytest.fixture(scope="module", params=CASES)
def case(request, meta):
    if request.param >= len(meta["prompts"]):
        pytest.skip("no such case in the fixtures")
    return request.param, load_file(os.path.join(FIXTURES, f"case_{request.param}.safetensors"))


def test_text_tokens(pipe, case, meta):
    i, ref = case
    assert rel(pipe.encode_prompt(meta["prompts"][i]), ref["cond"]) < 1e-4
    assert rel(pipe.encode_prompt(""), ref["neg_cond"]) < 1e-4


@torch.no_grad()
def test_structure_flow_call(pipe, case, meta, tol):
    _, ref = case
    device = pipe.device
    out = pipe.structure_transformer(ref["structure_noise"].to(device), torch.tensor(meta["timestep"], device=device), ref["cond"].to(device)).sample
    assert rel(out, ref["structure_flow_out"]) < tol["call"]


def test_structure_sampling(pipe, case, meta, tol):
    _, ref = case
    early = {}

    def grab(p, stage, step, t, kwargs):
        if step == meta["early_steps"] - 1:
            early["latents"] = kwargs["latents"].clone()

    coords, latent = pipe.sample_structure(ref["cond"], ref["neg_cond"], latents=ref["structure_noise"], callback_on_step_end=grab)
    assert rel(early["latents"], ref["structure_early"]) < tol["early"]
    assert rel(latent, ref["structure_latent"]) < tol["structure"]
    assert iou(coords, ref["coords"], 64) > tol["iou"]


@torch.no_grad()
def test_structure_decoder(pipe, case):
    _, ref = case
    logits = pipe.structure_decoder(ref["structure_latent"].to(pipe.device)).sample
    assert ((logits.cpu() > 0) == (ref["structure_logits"] > 0)).float().mean() > 0.9999
    assert torch.equal(torch.argwhere(logits[0, 0] > 0).cpu().int(), ref["coords"][:, 1:]) or iou(
        torch.argwhere(logits[0, 0] > 0), ref["coords"], 64) > 0.999


@torch.no_grad()
def test_latent_flow_call(pipe, case, meta, tol):
    _, ref = case
    device = pipe.device
    x = sc.SparseTensor(ref["coords"].to(device), ref["latent_noise"].to(device), 64, 1)
    out = pipe.latent_transformer(x, torch.tensor(meta["timestep"], device=device), ref["cond"].to(device)).sample
    assert torch.equal(out.coords.cpu(), ref["coords"])
    assert rel(out.feats, ref["latent_flow_out"]) < tol["call"]


def test_latent_sampling(pipe, case, meta, tol):
    _, ref = case
    early = {}

    def grab(p, stage, step, t, kwargs):
        if step == meta["early_steps"] - 1:
            early["latents"] = kwargs["latents"].feats.clone()

    slat = pipe.sample_latent(ref["cond"], ref["neg_cond"], ref["coords"][:, 1:], latents=ref["latent_noise"], callback_on_step_end=grab)
    assert torch.equal(slat.coords.cpu(), ref["coords"])
    assert rel(early["latents"], ref["latent_early"]) < tol["early"]
    assert rel(slat.feats, ref["latent"]) < tol["latent"]


@torch.no_grad()
def test_mesh_decoder(pipe, case, tol):
    _, ref = case
    device = pipe.device
    decoded = pipe.mesh_decoder(sc.SparseTensor(ref["coords"].to(device), ref["latent"].to(device), 64, 1)).sample
    assert decoded.resolution == 256 and decoded.feats.shape == ref["decoded_feats"].shape
    ours, theirs = torch.argsort(keys(decoded.coords, 256)), torch.argsort(keys(ref["decoded_coords"], 256))
    assert torch.equal(keys(decoded.coords, 256)[ours], keys(ref["decoded_coords"], 256)[theirs])
    a, b = decoded.feats.float().cpu()[ours], ref["decoded_feats"].float()[theirs]
    assert rel(a, b) < tol["decoded"]
    assert ((a[:, :8] > 1 / 256) == (b[:, :8] > 1 / 256)).float().mean() > tol["signs"]  # inside or outside, after the shift


def test_mesh_extraction(pipe, case):
    """The original's features in, the original's mesh out: the same faces in the same order."""
    _, ref = case
    decoded = sc.SparseTensor(ref["decoded_coords"].to(pipe.device), ref["decoded_feats"].float().to(pipe.device), 256, 1)
    raw = pipe.mesh_processor.postprocess(decoded, output_type="raw")
    assert raw.num_vertices == ref["vertices"].shape[0] and torch.equal(raw.faces, ref["faces"].long())
    assert (raw.vertices - ref["vertices"]).abs().max() < 1e-5
    colors = torch.cat([raw.vertex_attrs["color"], raw.vertex_attrs["normal_map"]], 1)
    assert (colors - ref["vertex_attrs"]).abs().max() < 1e-4


def test_from_prompt(pipe, case, meta, tol):
    """Prompt and stored noise in, raw mesh out: the whole pipeline. Sampling amplifies rounding differences, so
    the result is compared by its voxels and its size, not value by value."""
    i, ref = case
    structure = pipe(prompt=meta["prompts"][i], latents=ref["structure_noise"], output_type="latent", num_inference_steps={"latent": 1})
    coords = structure.latents[0].coords
    assert iou(coords, ref["coords"], 64) > tol["iou"]
    if coords.shape[0] != ref["coords"].shape[0]:
        pytest.skip("the voxels differ, so the stored latent noise does not fit them")
    out = pipe(prompt=meta["prompts"][i], latents={"structure": ref["structure_noise"], "latent": ref["latent_noise"]}, output_type="raw")
    raw = out.raw_meshes[0]
    assert abs(raw.num_faces - ref["faces"].shape[0]) / ref["faces"].shape[0] < tol["faces"]
    assert "color" in raw.vertex_attrs and float(raw.vertices.abs().max()) < 0.51
