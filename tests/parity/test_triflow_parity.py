"""TriFlow against fixtures written by the original code (tests/parity/make_triflow_fixtures.py).

Run with ``pytest -m parity``. Skipped when the fixtures or the weights are not on this machine. Each stage is
compared on its own, fed with the original's output of the stage before. The inputs of the networks are
sculptors' own preprocessing: the original's is built on MeshLib, which is not used. Its voxels are checked
against Open3D, as the original computes them, and its signed distances against trimesh.

Point SCULPTORS_TRIFLOW_PARITY_DIR at the float32 or the fp16 fixtures; the tolerances follow their precision.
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
# The geometry is checked on the two small inputs (box and cylinder, two spheres): the others only add size (dense
# meshes of 0.5 to 2M faces, minutes per step on the CPU). The full 50-step sampling runs on one input, the first
# steps on all. SCULPTORS_TRIFLOW_PARITY_FULL=1 runs everything on all five.
FULL = os.environ.get("SCULPTORS_TRIFLOW_PARITY_FULL") == "1"
GEOMETRY_CASES = (0, 1)
FULL_SAMPLING_CASES = (0,)
TOLERANCES = {
    # Measured on the 5 cases on the RTX PRO 6000 the fixtures were made on, with margin. Each fixture set is checked
    # with the pipeline in the same precision: float32, or the original's default (float32 weights, fp16 autocast).
    # "own": the original's own two sampling loops. "field_median", "field_over": per-voxel field error in voxels
    # (median, and share above half a voxel; those sit on voxels between two vertices).
    # float32: encoder 3.6-4.0e-4, call 1.0-1.7e-6, early <9e-8, final 3e-7 to 3.9e-6 (own 2.8e-6),
    # field median <0.009, over <0.6%.
    "float32": dict(call=5e-6, early=3e-7, final=1e-5, own=1e-5, sdf_latent=1e-3, field_median=0.02, field_over=0.012, raw=1e-3),
    # fp16 autocast: encoder 3.5-4.2e-4, call 1.0-1.2e-3, early <4.7e-4, final 1.1-1.9e-3 (own 0.7-1.2e-3),
    # field median <0.005, over <0.16%.
    "fp16": dict(call=3e-3, early=1e-3, final=5e-3, own=3e-3, sdf_latent=1e-3, field_median=0.01, field_over=0.004, raw=1e-2),
}


def rel(a, b) -> float:
    a, b = torch.as_tensor(a).cpu().double(), torch.as_tensor(b).cpu().double()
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
def pipe(meta):
    try:  # "auto" is the original's default: float32 weights under fp16 autocast
        pipe = sc.Pipeline.from_pretrained(PIPELINE, dtype=torch.float32 if meta[0]["precision"] == "float32" else "auto")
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


@pytest.fixture
def geometry(meta, request):
    """The geometry does not depend on the precision of the networks: checked once, on the float32 fixtures, and on
    the small inputs unless the full suite is asked for."""
    if meta[0]["precision"] != "float32":
        pytest.skip("geometry is checked on the float32 fixtures")
    if not FULL and request.node.callspec.params["case"] not in GEOMETRY_CASES:
        pytest.skip("geometry is checked on the small inputs; set SCULPTORS_TRIFLOW_PARITY_FULL=1 for all")


def test_voxelization(case, geometry):
    """``voxelize_surface`` finds the voxels Open3D finds, as the original's ``get_precise_occupancy``."""
    _, ref = case
    v, f = ref["collapsed_vertices"], ref["collapsed_faces"]
    assert keyset(voxelize_surface(v, f, 512)) == keyset(ref["open3d_fine"])
    assert keyset(voxelize_surface(v / 8, f, 64)) == keyset(ref["open3d_coarse"])
    assert keyset(ref["occ_fine"]) == keyset(ref["open3d_fine"]) and keyset(ref["occ_coarse"]) == keyset(ref["open3d_coarse"])


def test_signed_distance_band(case, geometry):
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


class _EnoughSteps(Exception):
    pass


def test_sampling(pipe, case, tol, request):
    """The first 3 steps of the 50-step schedule on every input; all 50 on one (on all with the full suite)."""
    info, ref = case
    assert rel(ref["latents_final"], ref["latents_sampler"]) < tol["own"]  # the fixture's loop is the original's sampler
    whole = FULL or request.node.callspec.params["case"] in FULL_SAMPLING_CASES
    early = {}

    def grab(p, stage, step, t, kwargs):
        if step == 2:
            early["latents"] = kwargs["latents"].feats.clone()
            if not whole:
                raise _EnoughSteps

    try:
        z = pipe.sample_field_latent(_shape_latents(ref, pipe.device), ref["occ_fine"], torch.tensor([float(info["face_count"])]),
                                     torch.tensor([info["quad_ratio"]]), latents=ref["noise"], callback_on_step_end=grab)
    except _EnoughSteps:
        z = None
    assert rel(early["latents"], ref["latents_early"]) < tol["early"]
    if z is not None:
        assert torch.equal(z.coords.cpu(), ref["latent_coords"])
        assert rel(z.feats, ref["latents_final"]) < tol["final"]


@torch.no_grad()
def test_field_decoder(pipe, case, tol):
    _, ref = case
    z = sc.SparseTensor(ref["latent_coords"].to(pipe.device), ref["latents_final"].to(pipe.device), 64, 1)
    voxels = torch.cat([torch.zeros(len(ref["field_coords"]), 1, dtype=torch.int32), ref["field_coords"]], 1)
    if "field_raw" in ref:  # the decoder's output itself
        raw = pipe.nvf_vae.decode(z, voxels.to(pipe.device)).sample.feats
        assert rel(raw, ref["field_raw"]) < tol["raw"]  # not yet measured: the first fixtures had no raw output
    # The field normalises the decoded direction. Between two vertices that direction is short, and tiny differences
    # turn it towards the other vertex: compare per voxel, not by the norm of the whole field.
    err = (pipe.decode_latents(z, voxels).feats.cpu().double() - ref["field"]).norm(dim=1) * 512
    assert err.median() < tol["field_median"] and (err > 0.5).double().mean() < tol["field_over"]


def test_reconstruction_steps(case, geometry):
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


def test_reconstruction(case, geometry):
    """The whole of ``topology_flow2mesh_QEM`` on the original's dense mesh and field.

    The constrained collapse turns rounding into different choices: TriFlow's own compiled fork, built on another
    machine, ends 0.5 to 1.4 voxels from the original's vertices on the same input. So the meshes are compared as
    surfaces (each one's vertices on the other's triangles) and by face count, and the vertices only within the
    fork's own spread. Measured on the 5 cases: face counts within 0.6%, surfaces within 0.016 voxel on average and
    0.64 at most, vertices 0.3 to 1.0 voxel apart."""
    info, ref = case
    shape = TriFlowShape(torch.zeros(0, 3), torch.zeros(0, 3), torch.zeros(0, 3), torch.zeros(0), ref["dense_vertices"].numpy(),
                         ref["dense_faces"].numpy(), torch.zeros(3), 1.0, 512)
    v, f = sc.TriFlowMeshProcessor().field_to_mesh(shape, ref["field_coords"].numpy(), ref["field"].numpy() * 512,
                                                   info["face_count"])
    fv, ff = ref["final_vertices"].numpy(), ref["final_faces"].numpy()
    assert abs(len(f) - len(ff)) <= 0.02 * len(ff)
    ours_on_theirs = SurfaceIndex(fv, ff, spacing=1.0).closest(v)[2]
    theirs_on_ours = SurfaceIndex(v, f, spacing=1.0).closest(fv)[2]
    assert ours_on_theirs.mean() < 0.05 and theirs_on_ours.mean() < 0.05
    assert ours_on_theirs.max() < 1.0 and theirs_on_ours.max() < 1.0
    from scipy.spatial import cKDTree
    spread = (cKDTree(fv).query(v)[0].mean() + cKDTree(v).query(fv)[0].mean()) / 2
    assert spread < 1.5  # voxels
