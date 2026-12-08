"""Measure TRELLIS.2 stages 2 and 3 against fixtures from the original code and print the numbers as JSON.

    python tests/parity/report_trellis2.py --fixtures <dir> [--pipeline <folder or repo>] [--output report.json]

It asserts nothing. Each step is fed with the original's output of the step before; the samplings
are also run from the stored noise. The pipeline runs in the precision the fixtures were written
in (float32, or the released mix of bfloat16 / float16 blocks) with models moved to the device one at a time.
"""

import argparse
import json
import os
import time

import torch
from safetensors.torch import load_file

import sculptors as sc
from sculptors.sparse.tensor import SparseTensor


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float().cpu(), b.float().cpu()
    return float((a - b).norm() / b.norm())


def keys(coords: torch.Tensor, r: int = 4096) -> torch.Tensor:
    c = coords.long().cpu()[:, -3:]
    return (c[:, 0] * r + c[:, 1]) * r + c[:, 2]


def align(coords: torch.Tensor, ref_coords: torch.Tensor):
    """(IoU of the two voxel sets, our rows and the reference's rows of the voxels they share, in the same order)."""
    a, b = keys(coords), keys(ref_coords)
    sa, ia = a.sort()
    sb, ib = b.sort()
    pos = torch.searchsorted(sb, sa).clamp_(max=sb.numel() - 1)
    hit = sb[pos] == sa
    shared = int(hit.sum())
    return shared / (a.numel() + b.numel() - shared), ia[hit], ib[pos[hit]]


def say(r: dict, _seen={}) -> None:
    """Print what was measured since the last call, so a crash keeps the numbers before it."""
    import sys

    new = {k: v for k, v in r.items() if _seen.get((r["case"], k)) is None}
    _seen.update({(r["case"], k): True for k in new})
    print("  ", json.dumps(new), file=sys.stderr, flush=True)


def sparse(coords3: torch.Tensor, feats: torch.Tensor, resolution: int, device) -> SparseTensor:
    batch = torch.zeros(coords3.shape[0], 1, dtype=torch.int32)
    return SparseTensor(torch.cat([batch, coords3.int().cpu()], 1).to(device), feats.to(device), resolution)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixtures", required=True)
    parser.add_argument("--pipeline", default="sculptors-community/TRELLIS.2-4B")
    parser.add_argument("--output")
    parser.add_argument("--cases", type=int, default=5)
    args = parser.parse_args()

    with open(os.path.join(args.fixtures, "meta.json")) as f:
        meta = json.load(f)
    device = meta["device"]
    native = meta.get("dtype", "float32") == "native"
    pipe = sc.Pipeline.from_pretrained(args.pipeline, dtype="auto" if native else torch.float32)
    pipe.enable_model_cpu_offload(device)
    t700 = torch.tensor(meta["timestep"])
    cases = []
    for i in range(args.cases):
        st = load_file(os.path.join(args.fixtures, f"structure_{i}.safetensors"))
        sh = load_file(os.path.join(args.fixtures, f"shape_{i}.safetensors"))
        coords32, coords_hr, resolution = st["coords_32"][:, 1:], sh["coords_hr"][:, 1:], int(sh["resolution"])
        r = {"case": i, "resolution": resolution, "tokens_lr": coords32.shape[0], "tokens_hr": coords_hr.shape[0]}
        cond, cond_hr = st["cond_512"].to(device), sh["cond_1024"].to(device)
        with torch.no_grad():
            with pipe.on_device(pipe.shape_transformer_512) as m:
                out = m(sh["noise_lr"][None].to(device), t700, cond, coords32.to(device)).sample[0]
                r["flow_512_call_rel"] = rel(out, sh["flow_out_lr"])
                # the same call again: how much this device's float32 differs from itself
                r["flow_512_repeat_rel"] = rel(m(sh["noise_lr"][None].to(device), t700, cond, coords32.to(device)).sample[0], out)
                if i == 0 and not native:
                    m.double()
                    out64 = m(sh["noise_lr"][None].to(device).double(), t700, cond.double(), coords32.to(device)).sample[0]
                    m.float()
                    r["flow_512_float32_vs_float64_rel"] = rel(out, out64)
                    r["flow_512_reference_vs_our_float64_rel"] = rel(sh["flow_out_lr"], out64)
            with pipe.on_device(pipe.shape_transformer_1024) as m:
                r["flow_1024_call_rel"] = rel(m(sh["noise_hr"][None].to(device), t700, cond_hr, coords_hr.to(device)).sample[0], sh["flow_out_hr"])

            # the two samplings, from stored noise
            early = {}

            def grab(p, stage, step, t, kw):
                if step == meta["early_steps"] - 1:
                    early["x"] = kw["latents"][0].clone()

            slat_lr, _ = pipe.sample_shape(cond, coords32, latents=sh["noise_lr"], callback_on_step_end=grab)
            r["slat_lr_early_rel"] = rel(early["x"], sh["slat_lr_early"])
            r["slat_lr_rel"] = rel(slat_lr.feats, sh["slat_lr"])

            # upsampling and the choice of the second sampling's voxels, from the original's 512 latent
            ref_lr = sparse(coords32, sh["slat_lr"], 32, device)
            with pipe.on_device(pipe.shape_decoder) as dec:
                up = dec.upsample(ref_lr, 4)
            r["upsampled_voxels_iou"] = align(up, sh["upsampled_coords"])[0]
            r["upsampled_voxels"] = [int(up.shape[0]), int(sh["upsampled_coords"].shape[0])]

            say(r)
            # the second sampling, on the original's voxels from the original's noise
            p = meta["shape_sampler"]
            high = pipe._sample_latent(
                pipe.shape_transformer_1024, coords_hr, cond_hr, sh["noise_hr"].shape[1], None, None, sh["noise_hr"], grab,
                num_inference_steps=p["steps"], guidance_scale=p["guidance_strength"], guidance_rescale=p["guidance_rescale"],
                guidance_interval=p["guidance_interval"], shift=p["rescale_t"])
            r["slat_hr_early_rel"] = rel(early["x"], sh["slat_hr_early"])
            r["slat_hr_rel"] = rel(pipe.shape_decoder.denormalize(high), sh["slat_hr"])
            say(r)

            # the whole cascade from the 512 noise: its voxels depend on our own 512 latent
            start = time.time()
            torch.cuda.reset_peak_memory_stats() if device.startswith("cuda") else None
            slat, res = pipe.sample_shape(cond, coords32, cond_hr, latents=sh["noise_lr"])
            r["cascade_seconds"] = time.time() - start
            r["cascade_resolution"] = res
            r["cascade_voxels_iou"] = align(slat.coords, sh["coords_hr"])[0]
            r["cascade_voxels"] = [int(slat.coords.shape[0]), int(coords_hr.shape[0])]
            say(r)

            # decoding, from the original's 1024 latent
            ref_slat = sparse(coords_hr, sh["slat_hr"], resolution // 16, device)
            start = time.time()
            mesh, subs, raw = pipe.decode_shape(ref_slat, resolution)
            r["decode_shape_seconds"] = time.time() - start
            iou, ours, theirs = align(raw.coords, sh["decoded_coords"])
            r["decoded_voxels_iou"], r["decoded_voxels"] = iou, [int(raw.coords.shape[0]), int(sh["decoded_coords"].shape[0])]
            h, ref_h = raw.feats.float().cpu()[ours], sh["decoded"].float()[theirs]
            r["decoded_rel"] = rel(h, ref_h)
            r["edge_flags_equal"] = float(((h[:, 3:6] > 0) == (ref_h[:, 3:6] > 0)).float().mean())
            # one mesh vertex per voxel, in voxel order, in both implementations
            diff = (mesh.vertices[ours] - sh["mesh_vertices"][theirs]).abs()
            r["mesh_vertices_max_abs_diff_in_voxels"] = float(diff.max()) * resolution
            r["mesh_vertices_mean_abs_diff_in_voxels"] = float(diff.mean()) * resolution
            r["mesh_faces"] = [int(mesh.num_faces), int(sh["mesh_faces"].shape[0])]
            if torch.equal(keys(raw.coords), keys(sh["decoded_coords"])) and mesh.num_faces == sh["mesh_faces"].shape[0]:
                r["mesh_faces_identical"] = float((mesh.faces == sh["mesh_faces"].long()).all(1).float().mean())
            for k, sub in enumerate(subs):
                ref_sub = sh[f"subdivision_{k}"]
                if sub.shape == ref_sub.shape:
                    r[f"subdivision_{k}_equal"] = float(((sub.cpu() > 0) == (ref_sub > 0)).float().mean())
            say(r)

            path = os.path.join(args.fixtures, f"texture_{i}.safetensors")
            if os.path.isfile(path) and pipe.texture_decoder is not None:
                tx = load_file(path)
                shape_cond = pipe.shape_decoder.normalize(sh["slat_hr"].to(device))
                with pipe.on_device(pipe.texture_transformer_1024) as m:
                    out = m(torch.cat([tx["noise"].to(device), shape_cond], -1)[None], t700, cond_hr, coords_hr.to(device)).sample[0]
                r["texture_flow_call_rel"] = rel(out, tx["flow_out"])
                tex = pipe.sample_texture(cond_hr, ref_slat, latents=tx["noise"], callback_on_step_end=grab)
                r["texture_slat_early_rel"] = rel(early["x"], tx["slat_early"])
                r["texture_slat_rel"] = rel(tex.feats, tx["slat"])
                start = time.time()
                vc, attrs = pipe.decode_texture(ref_slat.replace(tx["slat"].to(device)), subs)
                r["decode_texture_seconds"] = time.time() - start
                iou, ours, theirs = align(vc, tx["voxel_coords"])
                r["texture_voxels_iou"] = iou
                d = (attrs[ours] - tx["voxels"].float()[theirs]).abs()
                r["texture_voxels_rel"] = rel(attrs[ours], tx["voxels"][theirs])
                r["texture_voxels_mean_abs_diff"], r["texture_voxels_p999_abs_diff"] = float(d.mean()), float(d.flatten()[::97].quantile(0.999))
        if device.startswith("cuda"):
            r["peak_vram_gib"] = torch.cuda.max_memory_allocated() / 2**30
        print(json.dumps(r), flush=True)
        cases.append(r)
    if args.output:
        with open(args.output, "w") as f:
            json.dump({"meta": {k: meta[k] for k in ("reference_commit", "device", "dtype", "torch")}, "sculptors": sc.__version__, "sculptors_dtype": "auto" if native else "float32", "cases": cases}, f, indent=2)


if __name__ == "__main__":
    main()
