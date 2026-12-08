"""Measure TripoSG against fixtures from the original code and print the numbers as JSON.

    python tests/parity/report_triposg.py --fixtures <dir> [--pipeline <folder or repo>] [--output report.json]

Unlike ``test_triposg_parity.py`` this asserts nothing: it reports every stage, the timings and,
when the fixtures hold the original's mesh, how far this library's mesh is from it. The pipeline
runs in the dtype and on the device the fixtures were written with.
"""

import argparse
import json
import os
import time

import numpy as np
import PIL.Image
import torch
from safetensors.torch import load_file
from scipy.spatial import cKDTree

import sculptors as sc
from sculptors.geom import extract_surface, is_watertight


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float().cpu(), b.float().cpu()
    return float((a - b).norm() / b.norm())


def surface_points(vertices: np.ndarray, faces: np.ndarray, count: int, seed: int) -> np.ndarray:
    """``count`` points drawn uniformly by area from a triangle mesh."""
    rng = np.random.default_rng(seed)
    tri = vertices[faces].astype(np.float64)
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    pick = rng.choice(len(faces), count, p=area / area.sum())
    u, v = rng.random(count), rng.random(count)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    return tri[pick, 0] + u[:, None] * (tri[pick, 1] - tri[pick, 0]) + v[:, None] * (tri[pick, 2] - tri[pick, 0])


def mesh_distance(mesh, ref_vertices: np.ndarray, ref_faces: np.ndarray, count: int = 200_000) -> dict:
    """Point-to-point distances between samples of the two surfaces, both ways, in model units (the cube is 2 wide)."""
    ours = surface_points(mesh.vertices.cpu().numpy(), mesh.faces.cpu().numpy(), count, 0)
    theirs = surface_points(ref_vertices, ref_faces, count, 1)
    to_ref = cKDTree(theirs).query(ours)[0]
    to_ours = cKDTree(ours).query(theirs)[0]
    both = np.concatenate([to_ref, to_ours])
    return {"mean": float(both.mean()), "p99": float(np.quantile(both, 0.99)),
            "max_ours_to_ref": float(to_ref.max()), "max_ref_to_ours": float(to_ours.max())}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixtures", required=True)
    parser.add_argument("--pipeline", default="sculptors-community/TripoSG")
    parser.add_argument("--output")
    parser.add_argument("--resolution", type=int, default=512)
    args = parser.parse_args()

    with open(os.path.join(args.fixtures, "meta.json")) as f:
        meta = json.load(f)
    device, dtype = meta["device"], getattr(torch, meta.get("dtype", "float32"))
    pipe = sc.Pipeline.from_pretrained(args.pipeline, dtype=dtype).to(device)
    cuda = device.startswith("cuda")
    cases = []
    for i in range(len(meta["images"])):
        ref = load_file(os.path.join(args.fixtures, f"case_{i}.safetensors"))
        image = PIL.Image.open(os.path.join(args.fixtures, f"input_{i}.png"))
        r = {"case": i}
        with torch.no_grad():
            pixels = pipe.image_processor(images=image).pixel_values
            r["pixels_max_diff_levels"] = float((pixels - ref["pixel_values"]).abs().max() * 255 * 0.224)
            tokens = pipe.image_encoder(ref["pixel_values"].to(device, dtype)).last_hidden_state
            r["image_tokens_rel"] = rel(tokens, ref["image_embeds"])
            out = pipe.transformer(ref["noise"].to(device, dtype), torch.tensor(meta["dit_timestep"], device=device, dtype=dtype),
                                   ref["image_embeds"].to(device, dtype)).sample
            r["transformer_call_rel"] = rel(out, ref["dit_out"])
            field = pipe.vae.decode(ref["latents"].to(device, dtype), ref["points"]).sample
            r["vae_field_rel"] = rel(field, ref["logits"])
            r["vae_field_sign_agreement"] = float(((field.cpu() > 0) == (ref["logits"] > 0)).float().mean())

        early = {}

        def grab(p, stage, step, t, kwargs):
            if step == meta["early_steps"] - 1:
                early["latents"] = kwargs["latents"].clone()

        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.time()
        latents = pipe(image=image, latents=ref["noise"], num_inference_steps=meta["steps"],
                       guidance_scale=meta["guidance_scale"], output_type="latent", callback_on_step_end=grab).latents
        if cuda:
            torch.cuda.synchronize()
        r["seconds_per_step"] = (time.time() - start) / meta["steps"]
        r["latents_early_rel"] = rel(early["latents"], ref["latents_early"])
        r["latents_final_rel"] = rel(latents, ref["latents"])
        with torch.no_grad():
            field = pipe.vae.decode(latents, ref["points"]).sample.cpu()
        r["final_shape_sign_agreement"] = float(((field > 0) == (ref["logits"] > 0)).float().mean())

        mesh_path = os.path.join(args.fixtures, f"mesh_{i}.npz")
        if os.path.isfile(mesh_path):
            their = np.load(mesh_path)
            r["ref_faces"] = int(len(their["faces"]))
            # Same latents into both extractions: this isolates the extraction step.
            start = time.time()
            mesh = extract_surface(pipe.decode_latents(ref["latents"].to(device, dtype), args.resolution)[0]).to("cpu")
            r["extraction_seconds"] = time.time() - start
            r["faces"], r["watertight"] = mesh.num_faces, bool(is_watertight(mesh))
            r["mesh_same_latents"] = mesh_distance(mesh, their["vertices"], their["faces"])
            # From the image, through this library's own sampling loop.
            mesh = extract_surface(pipe.decode_latents(latents, args.resolution)[0]).to("cpu")
            r["mesh_end_to_end"] = mesh_distance(mesh, their["vertices"], their["faces"])
        if cuda:
            r["peak_vram_mib"] = torch.cuda.max_memory_allocated() / 2**20
        print(json.dumps(r), flush=True)
        cases.append(r)

    report = {"meta": meta, "sculptors": sc.__version__, "resolution": args.resolution, "cases": cases}
    if args.output:
        with open(args.output, "w") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
