"""TripoSG: one RGBA cut-out -> a mesh.

    python examples/triposg_image_to_mesh.py object.png out.glb --resolution 256 --steps 50

The first run downloads the original weights (about 8 GB) and converts them.
The image needs an alpha channel: no background remover ships yet.
"""

import argparse
import time

import PIL.Image
import torch

import sculptors as sc

parser = argparse.ArgumentParser()
parser.add_argument("image")
parser.add_argument("output")
parser.add_argument("--steps", type=int, default=50)
parser.add_argument("--resolution", type=int, default=512)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--faces", type=int, default=0, help="retopologize to this many faces (0: keep the raw mesh)")
args = parser.parse_args()

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
pipe = sc.Pipeline.from_pretrained("VAST-AI/TripoSG", dtype=torch.float16 if device == "cuda" else None).to(device)

start = time.time()
mesh = pipe(
    image=PIL.Image.open(args.image),  # keep the alpha channel: sc.load_image would drop it
    num_inference_steps=args.steps,
    resolution=args.resolution,
    generator=torch.Generator("cpu").manual_seed(args.seed),
    callback_on_step_end=lambda p, i, t, kw: print(f"step {i + 1}/{args.steps}", end="\r"),
).meshes[0]
print(f"{mesh.num_faces} faces in {time.time() - start:.0f}s, watertight: {sc.geom.is_watertight(mesh)}")
if args.faces:
    mesh = sc.ClassicalRetopologyPipeline()(mesh=mesh, face_count=args.faces).meshes[0]
    print(f"retopologized to {mesh.num_faces} faces")
sc.export_to_glb(mesh, args.output)
