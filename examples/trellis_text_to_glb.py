"""TRELLIS: a prompt -> a textured GLB.

    python examples/trellis_text_to_glb.py "a chair looking like an avocado" chair.glb --seed 1

The first run downloads the original weights (about 4.5 GB, plus the CLIP text encoder) and converts them.
The texture is baked from the colours the mesh decoder predicts; the original's Gaussian-based bake is not ported.
"""

import argparse
import time

import torch

import sculptors as sc

parser = argparse.ArgumentParser()
parser.add_argument("prompt")
parser.add_argument("output")
parser.add_argument("--steps", type=int, default=25)
parser.add_argument("--guidance", type=float, default=8.5, help="1 turns guidance off; the original's cfg_strength plus one")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--faces", type=int, default=50_000)
parser.add_argument("--texture-size", type=int, default=1024)
args = parser.parse_args()

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
pipe = sc.Pipeline.from_pretrained("microsoft/TRELLIS-text-xlarge", dtype="auto" if device == "cuda" else torch.float32).to(device)

start = time.time()
out = pipe(
    prompt=args.prompt,
    num_inference_steps=args.steps,
    guidance_scale=args.guidance,
    generator=torch.Generator("cpu").manual_seed(args.seed),
    output_type="raw",
    callback_on_step_end=lambda p, stage, i, t, kw: print(f"{stage} step {i + 1}/{args.steps}   ", end="\r"),
)
raw = out.raw_meshes[0]
print(f"raw mesh of {raw.num_faces} faces in {time.time() - start:.0f}s")
mesh = pipe.mesh_processor.postprocess(raw, face_count=args.faces, texture_size=args.texture_size, device=device)
print(f"finished mesh of {mesh.num_faces} faces, {args.texture_size} px texture, after {time.time() - start:.0f}s")
sc.export_to_glb(mesh, args.output)
