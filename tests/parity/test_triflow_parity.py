"""TriFlow against fixtures written by the original code (tests/parity/make_triflow_fixtures.py).

Run with ``pytest -m parity``. Skipped when the fixtures or the weights are not on this machine. Each stage is
compared on its own, fed with the original's output of the stage before. The inputs of the networks are
sculptors' own preprocessing: the original's is built on MeshLib, which is not used. Its voxels are checked
against Open3D, as the original computes them, and its signed distances against trimesh.

The tolerances below are provisional, set before the first run against fixtures: tighten them to what the first
run measures, as the other parity tests record.
"""

import json
import os

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

import sculptors as sc
from sculptors.geom import voxelize_surface
from sculptors.pipelines.triflow.geometry import (SurfaceIndex, coarse_children, geodesic_bilateral_filter,
                                                  priority_watershed)
from sculptors.pipelines.triflow.mesh_processor import TriFlowShape

pytestmark = pytest.mark.parity
FIXTURES = os.path.expanduser(os.environ.get("SCULPTORS_TRIFLOW_PARITY_DIR", "~/.cache/sculptors/parity/triflow"))
PIPELINE = os.environ.get("SCULPTORS_TRIFLOW_PIPELINE", "sculptors-community/TriFlow")  # a Hub id or a converted folder
REFERENCE = os.environ.get("SCULPTORS_TRIFLOW_REFERENCE", "~/workspace/3d_refs/triflow")  # for the input meshes
CASES = range(5)
TOLERANCES = {
    # one flow call; latents after 3 steps; at the end; SDF latent; decoded field
    "float32": dict(call=1e-3, early=1e-3, final=5e-2, sdf_latent=1e-3, field=1e-3),
    "fp16": dict(call=1e-2, early=1e-2, final=0.2, sdf_latent=1e-2, field=1e-2),
}


def rel(a, b) -> float:
    a, b = torch.as_tensor(a).double().cpu(), torch.as_tensor(b).double().cpu()
    return float((a - b).norm() / b.norm())


def keyset(coords) -> set:
    c = torch.as_tensor(coords).long()[:, -3:]
    return set(((c[:, 0] * 4096 + c[:, 1]) * 4096 + c[:, 2]).tolist())


@pytest.fixture(scope="module")
def meta():
    path = os.path.join(FIXTURES, "cases.json")
    if not os.path.isfile(path):
        pytest.skip(f"no fixtures in {FIXTURES}")
    with open(path) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def pipe():
    try:
        pipe = sc.Pipeline.from_pretrained(PIPELINE, dtype=torch.float32)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"TriFlow weights not available: {e}")
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    return pipe.to(device)


@pytest.fixture(scope="module", params=CASES)
def case(request, meta):
    if request.param >= len(meta):
        pytest.skip("no such case in the fixtures")
    ref = load_file(os.path.join(FIXTURES, f"case_{request.param}.safetensors"))
    ref.update(load_file(os.path.join(FIXTURES, f"input_{request.param}.safetensors")))
    return meta[request.param], ref


@pytest.fixture(scope="module")
def tol(meta):
    return TOLERANCES[meta[0]["precision"]]


def test_voxelization(case):
    """``voxelize_surface`` finds the voxels Open3D finds, as the original's ``get_precise_occupancy``."""
    _, ref = case
    v, f = ref["collapsed_vertices"], ref["collapsed_faces"]
    assert keyset(voxelize_surface(v, f, 512)) == keyset(ref["open3d_fine"])
    assert keyset(voxelize_surface(v / 8, f, 64)) == keyset(ref["open3d_coarse"])
    assert keyset(ref["occ_fine"]) == keyset(ref["open3d_fine"]) and keyset(ref["occ_coarse"]) == keyset(ref["open3d_coarse"])


def test_signed_distance_band(case):
    """The band's distances against trimesh's on a sample, to half precision; signs agree."""
    _, ref = case
    ours = ref["sdf_coarse2fine"].reshape(-1)[ref["sdf_sample_index"]].double() * 512
    theirs = ref["sdf_sample_trimesh"]
    assert (torch.sign(ours) == torch.sign(theirs)).double().mean() > 0.999
    assert (ours - theirs).abs().max() < 0.02  # voxels; half precision of up to 1/128 of the side is 0.004


@torch.no_grad()
def test_shape_encoder(pipe, case, tol):
    _, ref = case
    children = torch.as_tensor(coarse_children(ref["occ_coarse"].numpy(), 8))
    value = ref["sdf_coarse2fine"].reshape(-1) * torch.tensor(128.0, dtype=torch.float16)
    keep = value.abs() <= 1
    coords = torch.cat([torch.zeros(int(keep.sum()), 1, dtype=torch.int32), children[keep].int()], 1)
    latents = pipe.encode_shape(sc.SparseTensor(coords, value[keep].float()[:, None], 512, 1))
    assert keyset(latents.coords) == keyset(ref["sdf_latent_coords"])
    order = latents.lookup(ref["sdf_latent_coords"].to(latents.device)).cpu()
    assert rel(latents.feats.cpu()[order], ref["sdf_latent"]) < tol["sdf_latent"]


def _shape_latents(ref, device):
    return sc.SparseTensor(ref["sdf_latent_coords"].to(device), ref["sdf_latent"].to(device), 64, 1)


@torch.no_grad()
def test_flow_call(pipe, case, tol):
    info, ref = case
    device = pipe.device
    x = sc.SparseTensor(ref["latent_coords"].to(device), ref["noise"].to(device), 64, 1)
    out = pipe.transformer(x, torch.tensor([700.0], device=device), _shape_latents(ref, device),
                           torch.tensor([float(info["face_count"])], device=device),
                           torch.tensor([info["quad_ratio"]], device=device)).sample
    assert rel(out.feats, ref["velocity_t700"]) < tol["call"]


def test_sampling(pipe, case, tol):
    info, ref = case
    assert rel(ref["latents_final"], ref["latents_sampler"]) < 1e-6  # the fixture's loop is the original's sampler
    early = {}

    def grab(p, stage, step, t, kwargs):
        if step == 2:
            early["latents"] = kwargs["latents"].feats.clone()

    z = pipe.sample_field_latent(_shape_latents(ref, pipe.device), ref["occ_fine"], torch.tensor([float(info["face_count"])]),
                                 torch.tensor([info["quad_ratio"]]), latents=ref["noise"], callback_on_step_end=grab)
    assert torch.equal(z.coords.cpu(), ref["latent_coords"])
    assert rel(early["latents"], ref["latents_early"]) < tol["early"]
    assert rel(z.feats, ref["latents_final"]) < tol["final"]


@torch.no_grad()
def test_field_decoder(pipe, case, tol):
    _, ref = case
    z = sc.SparseTensor(ref["latent_coords"].to(pipe.device), ref["latents_final"].to(pipe.device), 64, 1)
    voxels = torch.cat([torch.zeros(len(ref["field_coords"]), 1, dtype=torch.int32), ref["field_coords"]], 1)
    field = pipe.decode_field(z, voxels)
    assert rel(field.feats, ref["field"]) < tol["field"]


def test_reconstruction_steps(case):
    _, ref = case
    coords, field = ref["field_coords"].numpy(), ref["field"].numpy()
    centres = coords.astype(float) + 0.5
    filtered = geodesic_bilateral_filter(coords, centres + field * 512, 6, 1.0, 1.0)
    assert np.abs(filtered - ref["filtered_targets"].numpy()).max() < 1e-6
    dense_v, dense_f = ref["dense_vertices"].numpy(), ref["dense_faces"].numpy()
    projected = SurfaceIndex(dense_v, dense_f).closest(ref["filtered_targets"].numpy())[0]
    assert np.abs(projected - ref["projected_targets"].numpy()).max() < 1e-3  # trimesh's, stored as float32
    targets, groups = priority_watershed(dense_v, dense_f, coords, ref["projected_targets"].numpy() - centres, 0.5)
    assert (groups == ref["watershed_groups"].numpy()).mean() > 0.999


def test_reconstruction(case):
    """The whole of ``topology_flow2mesh_QEM`` on the original's dense mesh and field: a mesh of about the same
    faces on the same surface. A flipped group or collapse cascades, so it is compared on metrics."""
    info, ref = case
    shape = TriFlowShape(torch.zeros(0, 3), torch.zeros(0, 3), torch.zeros(0, 3), torch.zeros(0), ref["dense_vertices"].numpy(),
                         ref["dense_faces"].numpy(), torch.zeros(3), 1.0, 512)
    v, f = sc.TriFlowMeshProcessor().field_to_mesh(shape, ref["field_coords"].numpy(), ref["field"].numpy() * 512,
                                                   info["face_count"])
    theirs = len(ref["final_faces"])
    assert abs(len(f) - theirs) <= max(2, 0.02 * theirs)
    from scipy.spatial import cKDTree
    d1 = cKDTree(ref["final_vertices"].numpy()).query(v)[0]
    d2 = cKDTree(v).query(ref["final_vertices"].numpy())[0]
    assert (d1.mean() + d2.mean()) / 2 < 0.5  # voxels
