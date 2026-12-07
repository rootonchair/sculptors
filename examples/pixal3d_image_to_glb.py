"""Pixal3D: one image -> a textured GLB whose shape lines up with the image.

    python examples/pixal3d_image_to_glb.py photo.jpg out.glb --fov 40

The first run downloads the original weights (24 GB, plus DINOv3: a gated repo your Hugging Face
account needs access to) and converts them. An image with an alpha channel is used as a cut-out.
For any other image the background is removed with BiRefNet (another 0.4 GB on first use).
``--fov`` is the horizontal field of view of the camera that took the picture, in degrees: the model was
trained with the true one, and the original estimates it with MoGe-2. Without it 49 degrees is assumed.
Measured on a CUDA GPU (6-11 GB peak); ``pip install -e ".[mesh,transformers]"`` for the simplifier and the image encoder.
"""

import argparse
import math
import time

import PIL.Image
import torch

import sculptors as sc

parser = argparse.ArgumentParser()
parser.add_argument("image")
parser.add_argument("output")
parser.add_argument("--fov", type=float, help="horizontal field of view in degrees")
parser.add_argument("--type", default="1536_cascade", choices=["1024_cascade", "1536_cascade"])
parser.add_argument("--faces", type=int, default=200_000)
parser.add_argument("--texture", type=int, default=2048, help="texture size in pixels")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
# the released half-precision mix on CUDA; float32 elsewhere
pipe = sc.Pipeline.from_pretrained("TencentARC/Pixal3D", dtype="auto" if device == "cuda" else torch.float32)
image = PIL.Image.open(args.image)  # keeps an alpha channel: sc.load_image would drop it
if image.mode != "RGBA":
    pipe.background_remover = sc.BiRefNet.from_pretrained("ZhengPeng7/BiRefNet")
pipe.enable_model_cpu_offload(device)  # one model on the device at a time

start = time.time()
out = pipe(image=image, fov=None if args.fov is None else math.radians(args.fov), pipeline_type=args.type,
           generator=torch.Generator("cpu").manual_seed(args.seed), output_type="raw")
print(f"{out.raw_meshes[0].num_faces} raw faces at {out.resolutions[0]} in {time.time() - start:.0f}s")
start = time.time()
# The two steps are separate here to time them; pipe(image=...).meshes[0] does both and returns the finished mesh.
mesh = pipe.mesh_processor.postprocess(out.raw_meshes[0], out.voxel_coords[0], out.voxel_attrs[0], out.resolutions[0],
                                       face_count=args.faces, texture_size=args.texture, device=device)
sc.export_to_glb(mesh, args.output)
print(f"{mesh.num_faces} faces, {args.texture}px textures -> {args.output} in {time.time() - start:.0f}s")
