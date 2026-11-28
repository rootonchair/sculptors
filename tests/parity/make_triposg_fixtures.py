"""Write TripoSG parity fixtures. Run this with the REFERENCE environment, not with sculptors installed.

    python tests/parity/make_triposg_fixtures.py --reference /path/to/TripoSG --device cuda --steps 50

Reference environment: a clone of https://github.com/VAST-AI-Research/TripoSG plus
torch, diffusers==0.30.3, transformers==4.45.2, einops, peft, jaxtyping, typeguard,
scikit-image, trimesh, omegaconf, opencv-python-headless, torchvision.

For each of 5 fixed inputs it stores what the original code produces at every stage:
preprocessed pixels, image tokens, one transformer call, the latents early in and at the end of the
sampling loop from stored noise, VAE logits at stored points and, on CUDA, the mesh from the
original extraction (``diso``, which only builds with CUDA; without it the mesh is left out).

The inputs are cut-outs made here from the reference repo's example images (they
ship without alpha, and the original would call RMBG-1.4 for them).
"""

import argparse
import json
import os
import subprocess
import sys
import types

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file

# Sampling amplifies rounding differences (1e-6 on the noise grows to a few percent in 10 steps), so the
# latents are also stored this early in the loop, where two implementations can still be compared tightly.
EARLY_STEPS = 3
IMAGES = ["hjswed.png", "iuvbww.png", "jkghed.png", "uegvsd.png", "yywdsd.png"]


def make_cutout(src: str, dst: str) -> None:
    """RGBA version of an example image: transparent where the pixel is close to the corner colour."""
    im = Image.open(src).convert("RGB")
    im.thumbnail((1024, 1024), Image.LANCZOS)
    arr = np.asarray(im).astype(np.int16)
    alpha = (np.abs(arr - arr[0, 0]).max(-1) > 12).astype(np.uint8) * 255
    Image.fromarray(np.dstack([arr.astype(np.uint8), alpha]), "RGBA").save(dst)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", required=True, help="path to the TripoSG clone")
    parser.add_argument("--output", default=os.path.expanduser("~/.cache/sculptors/parity/triposg"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance-scale", type=float, default=7.0)
    parser.add_argument("--dtype", default="float32", choices=["float32", "float16"])
    parser.add_argument("--weights", help="local folder with the original weights (default: download VAST-AI/TripoSG)")
    parser.add_argument("--commit", help="reference commit, when the clone has no .git")
    args = parser.parse_args()

    sys.path[:0] = [args.reference, os.path.join(args.reference, "scripts")]
    if not torch.cuda.is_available():  # the original hard-codes .cuda() in preprocessing and imports a CUDA-only extractor
        torch.Tensor.cuda = lambda self, *a, **k: self
        sys.modules.setdefault("diso", types.SimpleNamespace(DiffDMC=None))
    from huggingface_hub import snapshot_download
    from image_process import prepare_image
    from triposg.pipelines.pipeline_triposg import TripoSGPipeline

    os.makedirs(args.output, exist_ok=True)
    dtype = getattr(torch, args.dtype)
    pipe = TripoSGPipeline.from_pretrained(args.weights or snapshot_download("VAST-AI/TripoSG")).to(args.device, dtype)

    for i, name in enumerate(IMAGES):
        png = os.path.join(args.output, f"input_{i}.png")
        make_cutout(os.path.join(args.reference, "assets", "example_data", name), png)
        prepared = prepare_image(png, bg_color=np.array([1.0, 1.0, 1.0]), rmbg_net=None)
        pixel_values = pipe.feature_extractor_dinov2(prepared, return_tensors="pt").pixel_values
        with torch.no_grad():
            image_embeds, _ = pipe.encode_image(prepared, args.device, 1)
            noise = torch.randn(1, 2048, 64, generator=torch.Generator().manual_seed(i))
            timestep = torch.tensor([700.0], device=args.device)
            dit_out = pipe.transformer(noise.to(args.device, dtype), timestep.to(dtype), encoder_hidden_states=image_embeds, return_dict=False)[0]

            final = {}

            def grab(p, step, t, kwargs):
                final["latents"] = kwargs["latents"].clone()
                if step == EARLY_STEPS - 1:
                    final["early"] = kwargs["latents"].clone()
                return {}

            try:  # the sampling loop is the original's; only its mesh extraction cannot run without CUDA
                mesh = pipe(image=prepared, latents=noise.clone(), num_inference_steps=args.steps,
                            guidance_scale=args.guidance_scale, callback_on_step_end=grab).meshes[0]
                np.savez(os.path.join(args.output, f"mesh_{i}.npz"), vertices=np.asarray(mesh.vertices, np.float32),
                         faces=np.asarray(mesh.faces, np.int64))
            except Exception as e:  # noqa: BLE001
                if "latents" not in final:
                    raise
                print(f"  (mesh extraction skipped: {type(e).__name__}: {e})")
            latents = final["latents"]
            points = torch.rand(1, 20000, 3, generator=torch.Generator().manual_seed(100 + i)) * 2 - 1
            logits = pipe.vae.decode(latents, sampled_points=points.to(args.device, dtype)).sample[..., 0]
        save_file({k: v.detach().float().cpu().contiguous() for k, v in dict(
            pixel_values=pixel_values, image_embeds=image_embeds, noise=noise, dit_out=dit_out, latents=latents,
            latents_early=final["early"],
            points=points, logits=logits).items()}, os.path.join(args.output, f"case_{i}.safetensors"))
        print(f"case {i} ({name}): latents std {latents.std().item():.4f}, inside fraction {(logits > 0).float().mean().item():.4f}")

    import diffusers
    import transformers

    commit = args.commit or subprocess.run(["git", "-C", args.reference, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    with open(os.path.join(args.output, "meta.json"), "w") as f:
        json.dump({"reference_commit": commit, "device": args.device, "dtype": args.dtype, "steps": args.steps, "guidance_scale": args.guidance_scale,
                   "dit_timestep": 700.0, "early_steps": EARLY_STEPS, "torch": torch.__version__, "diffusers": diffusers.__version__,
                   "transformers": transformers.__version__, "images": IMAGES}, f, indent=2)


if __name__ == "__main__":
    main()
