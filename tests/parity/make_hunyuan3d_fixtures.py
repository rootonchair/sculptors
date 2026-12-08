"""Write Hunyuan3D 2.1 (shape) parity fixtures. Run this with the REFERENCE environment, not with sculptors installed.

    HY3DGEN_MODELS=/path/to/models python tests/parity/make_hunyuan3d_fixtures.py \
        --reference /path/to/Hunyuan3D-2.1 --output ~/.cache/sculptors/parity/hunyuan3d [--cases 1 --steps 3]

``$HY3DGEN_MODELS/hunyuan3d-2.1/hunyuan3d-dit-v2-1`` holds the original ``config.yaml`` and ``model.fp16.ckpt``.
Reference environment: the original's ``hy3dshape`` package and its requirements (torch, diffusers, transformers,
timm, opencv, scikit-image, trimesh). The pipeline runs as the original's ``from_pretrained`` loads it, in float16.

For each of 5 images it stores, stage by stage: the preprocessed image and mask, the image tokens, stored starting
noise, one call of the transformer on it, the latents after 3 steps and at the end (from the original's own loop,
and checked against its ``__call__`` with the same generator), the VAE's logits at 200,000 fixed points, and the
mesh of the original's dense marching cubes. ``--cases 1 --steps 3`` is the dry run.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from safetensors.torch import save_file

IMAGES = ["hy3dshape/demos/demo.png", "assets/example_images/004.png", "assets/example_images/052.png",
          "assets/example_images/073.png", "assets/example_images/075.png"]
SEED, TIMESTEP, EARLY_STEPS, NUM_POINTS = 0, 0.3, 3, 200_000
GUIDANCE, OCTREE_RESOLUTION, BOX_V = 5.0, 384, 1.01


class _Unavailable:
    """Stands for an attribute of a stubbed package: fine in annotations and imports, an error when used."""

    def __init__(self, name):
        self._name = name

    def __getattr__(self, attr):
        if attr.startswith("__"):
            raise AttributeError(attr)
        return _Unavailable(f"{self._name}.{attr}")

    def __call__(self, *args, **kwargs):
        raise RuntimeError(f"{self._name} was called, but its package is only a stub in the fixture environment")


def _stub_missing(names) -> None:
    """Let ``import name`` succeed for packages that are not installed; any call into them raises."""
    import importlib.util
    import types

    for name in names:
        if importlib.util.find_spec(name) is None:
            module = types.ModuleType(name)

            def missing(attr, name=name):
                if attr.startswith("__"):  # introspection (inspect looks for __file__): not a use
                    raise AttributeError(attr)
                return _Unavailable(f"{name}.{attr}")

            module.__getattr__ = missing
            sys.modules[name] = module


def t(x):
    return x.detach().cpu().contiguous()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--reference", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--cases", type=int, default=len(IMAGES))
    parser.add_argument("--steps", type=int, default=50)
    args = parser.parse_args()
    ref = os.path.abspath(args.reference)
    sys.path.insert(0, os.path.join(ref, "hy3dshape"))
    _stub_missing(["pymeshlab"])  # imported by hy3dshape's mesh post-processors, which this path never runs
    import PIL.Image
    from diffusers.utils.torch_utils import randn_tensor
    from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline, retrieve_timesteps

    os.makedirs(args.output, exist_ok=True)
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained("hunyuan3d-2.1")  # float16 on CUDA, the original's default
    device, dtype = pipe.device, pipe.dtype
    gen = torch.Generator("cpu").manual_seed(1234)
    points = (torch.rand(1, NUM_POINTS, 3, generator=gen) * 2 - 1) * BOX_V
    meta = []
    for case, rel in enumerate(IMAGES[:args.cases]):
        print(f"[{case}] {rel}", flush=True)
        image = PIL.Image.open(os.path.join(ref, rel)).convert("RGBA")
        with torch.no_grad():
            cond_inputs = pipe.prepare_image(image)
            img = cond_inputs.pop("image")
            cond = pipe.encode_cond(image=img, additional_cond_inputs=cond_inputs, do_classifier_free_guidance=True,
                                    dual_guidance=False)  # {"main": cat([cond, uncond])}
            out = {"image": t(img), "mask": t(cond_inputs["mask"]), "cond": t(cond["main"][:1])}
            generator = torch.Generator(device).manual_seed(SEED + case)
            noise = randn_tensor((1, *pipe.vae.latent_shape), generator=generator, device=device, dtype=dtype)
            out["noise"] = t(noise)
            x = torch.cat([noise] * 2)
            ts = torch.tensor([TIMESTEP] * 2, device=device, dtype=dtype)
            out["velocity"] = t(pipe.model(x, ts, cond))
            out["timestep"] = torch.tensor(TIMESTEP)

            # the original's loop of Hunyuan3DDiTFlowMatchingPipeline.__call__, keeping the latents early on
            sigmas = np.linspace(0, 1, args.steps)
            timesteps, _ = retrieve_timesteps(pipe.scheduler, args.steps, device, sigmas=sigmas)
            latents = noise.clone()
            for i, step_t in enumerate(timesteps):
                timestep = step_t.expand(2).to(latents.dtype) / pipe.scheduler.config.num_train_timesteps
                pred = pipe.model(torch.cat([latents] * 2), timestep, cond)
                c, u = pred.chunk(2)
                latents = pipe.scheduler.step(u + GUIDANCE * (c - u), step_t, latents).prev_sample
                if i + 1 == EARLY_STEPS:
                    out["latents_early"] = t(latents)
            out["latents"] = t(latents)
            check = pipe(image=image, num_inference_steps=args.steps, guidance_scale=GUIDANCE, output_type="latent",
                         generator=torch.Generator(device).manual_seed(SEED + case), enable_pbar=False)
            out["latents_call"] = t(check)

            decoded = pipe.vae(1.0 / pipe.vae.scale_factor * latents)
            logits = torch.cat([pipe.vae.geo_decoder(queries=points[:, s:s + 8000].to(device, dtype), latents=decoded)
                                for s in range(0, NUM_POINTS, 8000)], dim=1)
            out["points"], out["logits"] = t(points), t(logits[..., 0].float())
            mesh = pipe._export(latents, "trimesh", BOX_V, 0.0, 8000, OCTREE_RESOLUTION, None, enable_pbar=False)[0]
            if mesh is None:  # no surface in the field (a dry run of a few steps)
                out["mesh_vertices"], out["mesh_faces"] = torch.zeros(0, 3), torch.zeros(0, 3, dtype=torch.int64)
            else:
                out["mesh_vertices"] = torch.as_tensor(np.asarray(mesh.vertices), dtype=torch.float32)
                out["mesh_faces"] = torch.as_tensor(np.asarray(mesh.faces), dtype=torch.int64)
        save_file(out, os.path.join(args.output, f"case_{case}.safetensors"))
        meta.append({"image": rel, "seed": SEED + case, "steps": args.steps, "guidance_scale": GUIDANCE,
                     "octree_resolution": OCTREE_RESOLUTION, "box_v": BOX_V, "dtype": str(dtype)})
    with open(os.path.join(args.output, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("wrote", args.output, "- peak VRAM", torch.cuda.max_memory_allocated() // 2**20, "MiB")


if __name__ == "__main__":
    main()
