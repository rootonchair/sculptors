"""Write TriFlow parity fixtures, in two steps. MeshLib is not used anywhere: it is unstable and leaks memory.

1. With sculptors installed, prepare the inputs of the 5 meshes of the original's ``data/dummy_input``:

       python tests/parity/make_triflow_fixtures.py prepare --reference /path/to/triflow --output ~/.cache/sculptors/parity/triflow

   This runs sculptors' own preprocessing (in place of the original's, which is built on MeshLib) and stores, per
   mesh, the surface voxels, the coarse voxels with the signed distance of their fine voxels as the original lays
   it out, the input after the short-edge collapse, and the dense mesh the result is simplified from.

2. In the REFERENCE environment, from the root of a clone of https://github.com/DerKleineLi/triflow set up by its
   ``setup.sh`` (CUDA, torchsparse, spconv, flash-attn, numba, Open3D, trimesh with rtree, the pyfqmr fork) with
   its checkpoints in ``checkpoints/``:

       cd /path/to/triflow && source .env
       python /path/to/sculptors/tests/parity/make_triflow_fixtures.py reference --output ~/.cache/sculptors/parity/triflow

   This feeds the prepared inputs to the original networks and to the original reconstruction steps that do not
   use MeshLib, and stores every stage: the SDF latent, stored starting noise, one call of the flow model, the
   latents after 3 steps and at the end of the sampling, the decoded field, the filtered targets, the watershed
   groups and the final mesh. The steps the original runs with MeshLib are taken from independent tools instead:
   the voxels from Open3D (as the original does), the projection of the targets from trimesh, and a sample of
   signed distances from trimesh. No module of the original that imports MeshLib is imported.

``--precision fp16`` runs the networks under the fp16 autocast of ``inference.py``; ``float32`` without it.
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch
from safetensors.torch import load_file, save_file

CASES = 5
SEED = 0
TIMESTEP = 700.0
EARLY_STEPS = 3
SDF_SAMPLE = 20_000
FACE_COUNT, QUAD_RATIO, QEM_THRESHOLD = 4000, 0.95, 12.0
SMOOTH = {"threshold": 6, "sigma_s": 1.0, "sigma_r": 1.0}
ROOT_THRESHOLD, MERGE_THRESHOLD, TARGET_WEIGHT = 0.5, 1.0, 0.1


def t(x, dtype=None):
    x = x if isinstance(x, torch.Tensor) else torch.as_tensor(np.asarray(x))
    x = x.detach().cpu().contiguous()
    return x.to(dtype) if dtype is not None else x


# -- step 1: sculptors ------------------------------------------------------------------------------------------------
def prepare(reference: str, output: str) -> None:
    import sculptors as sc
    from sculptors.pipelines.triflow.constrained_qem import collapse_short_edges
    from sculptors.pipelines.triflow.geometry import coarse_children, pack_mesh

    os.makedirs(output, exist_ok=True)
    proc = sc.TriFlowMeshProcessor()
    paths = sorted(glob.glob(os.path.join(os.path.expanduser(reference), "data/dummy_input/*/*.obj")))[:CASES]
    index = []
    for case, path in enumerate(paths):
        print(f"[{case}] {path}")
        mesh = sc.load_mesh(path)
        shape = proc.preprocess(mesh).shapes[0]
        # the collapsed input in voxel units, as _preprocess makes it
        v = mesh.vertices.double()
        grid = ((v - shape.center.double()) * shape.scale + shape.resolution / 2).float().double().numpy()
        gv, gf = collapse_short_edges(*pack_mesh(grid, mesh.faces.numpy()), proc.config["min_edge_length"])
        # the signed distances of the fine voxels of every coarse voxel, in units of the grid's side and in half
        # precision as the original stores them; outside the band any value beyond it
        children = torch.as_tensor(coarse_children(shape.coarse_coords.numpy(), 8)).int()
        sdf = torch.ones(len(children), dtype=torch.float16)
        band = sc.SparseTensor(torch.cat([torch.zeros(len(children), 1, dtype=torch.int32), children], 1),
                               torch.zeros(len(children), 0), 512)
        rows = band.lookup(torch.cat([torch.zeros(len(shape.sdf_coords), 1, dtype=torch.int32), shape.sdf_coords], 1))
        sdf[rows] = (shape.sdf_values.half() / torch.tensor(128.0, dtype=torch.float16))
        save_file({"occ_fine": t(shape.voxel_coords, torch.int32), "occ_coarse": t(shape.coarse_coords, torch.int32),
                   "sdf_coarse2fine": sdf.reshape(-1, 512).contiguous(),
                   "collapsed_vertices": t(gv, torch.float64), "collapsed_faces": t(gf, torch.int64),
                   "dense_vertices": t(shape.dense_vertices, torch.float64), "dense_faces": t(shape.dense_faces, torch.int64)},
                  os.path.join(output, f"input_{case}.safetensors"))
        index.append({"path": os.path.relpath(path, os.path.expanduser(reference)), "scale": shape.scale,
                      "center": shape.center.tolist(), "face_count": FACE_COUNT, "quad_ratio": QUAD_RATIO})
    with open(os.path.join(output, "inputs.json"), "w") as f:
        json.dump(index, f, indent=2)
    print("wrote", output)


# -- step 2: the original, without MeshLib ----------------------------------------------------------------------------
def _pack(mesh):
    """The original's ``pack_trimesh``, inlined: its module imports MeshLib."""
    import trimesh

    trimesh.grouping.merge_vertices(mesh, merge_tex=True, merge_norm=True, digits_vertex=5)
    mesh.update_faces(mesh.unique_faces())
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    return mesh


def reference(output: str, precision: str) -> None:
    import open3d as o3d
    import pyfqmr_triflow
    import trimesh
    from accelerate import Accelerator
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate

    sys.path.insert(0, os.getcwd())
    from triflow.utils.nvv import filter_nvv_geodesic_fast, get_target_point_priority_watershed
    from direct3d_s2.modules.sparse import SparseTensor as D3SparseTensor
    from triflow.utils.sampling import FlowEulerSampler
    from triflow.utils.sparse_voxel import find_coords_indices

    with open(os.path.join(output, "inputs.json")) as f:
        inputs = json.load(f)
    with initialize_config_dir(version_base=None, config_dir=os.path.abspath("configs")):  # the clone's, not this file's
        cfg = compose(config_name="trellis_slatflow_latent_512")
    models = {}
    for key, file in (("model", "flow_model"), ("sdf_vae", "sdf_vae"), ("nvv_vae", "nvv_vae")):
        m = instantiate(cfg.trainer[key])
        m.load_state_dict(load_file(f"checkpoints/{file}.safetensors", device="cpu"))
        models[key] = m.eval().cuda()
    accelerator = Accelerator(mixed_precision="fp16" if precision == "fp16" else "no")
    pre_process = instantiate(cfg.trainer.pre_process_data)(accelerator, models["nvv_vae"])
    post_process = instantiate(cfg.trainer.post_process_recon)(accelerator, models["nvv_vae"])
    get_cond = instantiate(cfg.trainer.get_cond)(accelerator, models["sdf_vae"])
    sampler = FlowEulerSampler(1e-5)
    device = accelerator.device

    for case, info in enumerate(inputs):
        print(f"[{case}] {info['path']}")
        inp = load_file(os.path.join(output, f"input_{case}.safetensors"))
        out = {}
        # the voxels, by Open3D as the original's get_precise_occupancy, on the collapsed input
        collapsed = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(inp["collapsed_vertices"].numpy()),
                                              o3d.utility.Vector3iVector(inp["collapsed_faces"].numpy().astype(np.int32)))
        for name, scale, res in (("open3d_fine", 1.0, 512), ("open3d_coarse", 1 / 8, 64)):
            m = o3d.geometry.TriangleMesh(collapsed)
            m.scale(scale, center=(0.0, 0.0, 0.0))
            grid = o3d.geometry.VoxelGrid.create_from_triangle_mesh_within_bounds(m, 1.0, (0.0, 0.0, 0.0), (res, res, res))
            idx = np.array([v.grid_index for v in grid.get_voxels()], dtype=np.int32).reshape(-1, 3)
            out[name] = t(idx[((idx >= 0) & (idx < res)).all(1)], torch.int32)
        # signed distances on a sample of the band, by trimesh (the original uses MeshLib)
        tm = trimesh.Trimesh(inp["collapsed_vertices"].numpy(), inp["collapsed_faces"].numpy(), process=False)
        values = inp["sdf_coarse2fine"].reshape(-1).float() * 128
        band = torch.nonzero(values.abs() <= 1).squeeze(1)
        pick = band[torch.randperm(len(band), generator=torch.Generator().manual_seed(case))[:SDF_SAMPLE]]
        a = torch.arange(8)
        d = torch.stack(torch.meshgrid(a, a, a, indexing="ij"), -1).reshape(-1, 3)
        children = (inp["occ_coarse"].long()[:, None] * 8 + d[None]).reshape(-1, 3)
        points = children[pick].double().numpy() + 0.5
        out.update(sdf_sample_index=t(pick, torch.int64), sdf_sample_trimesh=t(-trimesh.proximity.signed_distance(tm, points), torch.float64))

        # the networks, on the prepared inputs, as inference.py runs them
        occ_fine = torch.cat([torch.zeros(len(inp["occ_fine"]), 1, dtype=torch.int32), inp["occ_fine"]], 1).to(device)
        occ_coarse = torch.cat([torch.zeros(len(inp["occ_coarse"]), 1, dtype=torch.int32), inp["occ_coarse"]], 1).to(device)
        data = {"occ_fine": occ_fine, "nvv_fine": torch.zeros(len(occ_fine), 3, dtype=torch.float16 if precision == "fp16" else torch.float32, device=device),
                "res_fine": torch.tensor([512], device=device), "occ_coarse": occ_coarse,
                # half precision as the original stores it; without autocast the float32 layers need float32 values,
                # which hold the same numbers (the scaling by 128 is exact either way)
                "sdf_coarse2fine": inp["sdf_coarse2fine"].to(device, torch.float16 if precision == "fp16" else torch.float32),
                "res_coarse": torch.tensor([64], device=device),
                "face_count": torch.tensor([info["face_count"]], device=device),
                "quad_ratio": torch.tensor([info["quad_ratio"]], device=device)}
        torch.manual_seed(SEED + case)
        clean = pre_process(data)  # only its voxels are used: the noise is drawn on them
        noise = clean.replace(torch.randn_like(clean.feats))
        cond = get_cond({"data": data})
        out.update(latent_coords=t(noise.coords, torch.int32), noise=t(noise.feats, torch.float32),
                   sdf_latent_coords=t(cond["sdf_latent"].coords, torch.int32), sdf_latent=t(cond["sdf_latent"].feats, torch.float32))
        with torch.no_grad(), accelerator.autocast():
            out["velocity_t700"] = t(models["model"](noise, torch.tensor([TIMESTEP], device=device), cond).feats, torch.float32)
            t_seq = np.linspace(1, 0, 51)
            x = noise
            for i, (ti, tp) in enumerate(zip(t_seq[:-1], t_seq[1:])):
                x = sampler.sample_once(models["model"], x, ti, tp, cond).pred_x_prev
                if i + 1 == EARLY_STEPS:
                    out["latents_early"] = t(x.feats, torch.float32)
            out["latents_final"] = t(x.feats, torch.float32)
            out["latents_sampler"] = t(sampler.sample(models["model"], noise=noise, cond=cond, steps=50, verbose=False).samples.feats,
                                       torch.float32)
        recon = post_process(data, x)
        coords, nvv = recon["occ_fine"][:, 1:].cpu().numpy(), recon["nvv_fine"].cpu().numpy()
        out.update(field_coords=t(coords, torch.int32), field=t(nvv, torch.float64))
        # the decoder's own output, before the direction is normalised: comparable without that amplification
        with torch.no_grad(), accelerator.autocast():
            raw = models["nvv_vae"].decoder(D3SparseTensor(coords=x.coords, feats=x.feats), fine_coords=data["occ_fine"])
        out["field_raw"] = t(raw.feats[find_coords_indices(data["occ_fine"], raw.coords)], torch.float32)

        # topology_flow2mesh_QEM, step by step; the projection by trimesh in place of MeshLib's
        dense = trimesh.Trimesh(inp["dense_vertices"].numpy(), inp["dense_faces"].numpy(), process=False)
        centres = coords.astype(float) + 0.5
        filtered = filter_nvv_geodesic_fast(coords, centres + nvv * 512, threshold=SMOOTH["threshold"],
                                            sigma_s=SMOOTH["sigma_s"], sigma_r=SMOOTH["sigma_r"])
        projected = trimesh.proximity.closest_point(dense, filtered)[0].astype(np.float32)
        targets, groups = get_target_point_priority_watershed(dense, coords, projected - centres, root_threshold=ROOT_THRESHOLD)
        ids, counts = np.unique(groups, return_counts=True)
        weights = np.zeros(len(dense.vertices))
        weights[ids] = counts * TARGET_WEIGHT
        q = np.zeros((len(targets), 10))
        q[:, 0] = q[:, 4] = q[:, 7] = weights
        q[:, 3], q[:, 6], q[:, 8] = -weights * targets[:, 0], -weights * targets[:, 1], -weights * targets[:, 2]
        q[:, 9] = weights * (targets ** 2).sum(1)
        simplifier = pyfqmr_triflow.Simplify()
        simplifier.setMesh(dense.vertices, dense.faces)
        simplifier.simplify_mesh(target_count=info["face_count"], aggressiveness=7, max_iterations=200, preserve_border=False,
                                 verbose=False, lossless=False, threshold_lossless=QEM_THRESHOLD, custom_quadratics=q,
                                 target_vertex_ids=groups, min_edge_length=MERGE_THRESHOLD)
        v, f, _ = simplifier.getMesh()
        final = _pack(trimesh.Trimesh(vertices=v, faces=f, process=False))
        out.update(filtered_targets=t(filtered, torch.float64), projected_targets=t(projected, torch.float64),
                   watershed_targets=t(targets, torch.float64), watershed_groups=t(groups, torch.int64),
                   final_vertices=t(final.vertices, torch.float64), final_faces=t(final.faces, torch.int64))
        assert "meshlib" not in sys.modules, "an import loaded MeshLib"
        save_file(out, os.path.join(output, f"case_{case}.safetensors"))
        info["precision"] = precision
    with open(os.path.join(output, "cases.json"), "w") as f:
        json.dump(inputs, f, indent=2)
    print("wrote", output, "- peak VRAM", torch.cuda.max_memory_allocated() // 2**20, "MiB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=["prepare", "reference"])
    parser.add_argument("--output", required=True)
    parser.add_argument("--reference", default=".", help="prepare: the clone of the original, for its sample meshes")
    parser.add_argument("--precision", choices=["fp16", "float32"], default="float32")
    args = parser.parse_args()
    output = os.path.expanduser(args.output)
    if args.step == "prepare":
        prepare(args.reference, output)
    else:
        reference(output, args.precision)


if __name__ == "__main__":
    main()
