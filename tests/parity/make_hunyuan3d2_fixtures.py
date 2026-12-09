"""Write Hunyuan3D 2.0 (shape) parity fixtures. Run this with the REFERENCE environment, not with sculptors installed.

    HY3DGEN_MODELS=/path/to/models python tests/parity/make_hunyuan3d2_fixtures.py \
        --reference /path/to/Hunyuan3D-2 --output ~/.cache/sculptors/parity/hunyuan3d2 [--cases 1 --steps 3]

``$HY3DGEN_MODELS/tencent/Hunyuan3D-2mini`` and ``.../Hunyuan3D-2mv`` hold the original folders. Three variants
cover every path of the port: 2mini (classifier-free guidance), 2mini-turbo (guidance embedding, the consistency
schedule, a 1022-pixel image encoder input, 3072 latent tokens, and its turbo VAE) and 2mv-fast (several views on
the full-size transformer). The other variants share these paths with other weights. The pipeline runs as the
original's ``from_pretrained`` loads it, in float16.

For each variant and input it stores the preprocessed images, the image tokens, stored starting noise, one call of
the transformer, the latents after 3 steps and at the end of the original's loop (checked against its ``__call__``
with the same generator), and the VAE's logits at 50,000 fixed points. Meshes are not stored: the extraction is
Hunyuan3D 2.1's, compared in its own suite. ``--cases 1 --steps 3`` is the dry run.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from safetensors.torch import save_file

VARIANTS = [  # (name, repo, subfolder, inputs, turbo VAE folder)
    ("mini", "tencent/Hunyuan3D-2mini", "hunyuan3d-dit-v2-mini", ["assets/demo.png", "assets/example_images/052.png"], None),
    ("mini-turbo", "tencent/Hunyuan3D-2mini", "hunyuan3d-dit-v2-mini-turbo", ["assets/demo.png", "assets/example_images/073.png"],
     "hunyuan3d-vae-v2-mini-turbo"),
    ("mv-fast", "tencent/Hunyuan3D-2mv", "hunyuan3d-dit-v2-mv-fast",
     [{v: f"assets/example_mv_images/1/{v}.png" for v in ("front", "left", "back")},
      {v: f"assets/example_mv_images/2/{v}.png" for v in ("front", "back")}], None),
]
SEED, TIMESTEP, EARLY_STEPS, NUM_POINTS, GUIDANCE = 0, 0.3, 3, 50_000, 5.0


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
    parser.add_argument("--cases", type=int, default=2)
    parser.add_argument("--steps", type=int, default=None, help="default: the variant's (50, or 5 for turbo)")
    args = parser.parse_args()
    ref = os.path.abspath(args.reference)
    sys.path.insert(0, ref)
    _stub_missing(["pymeshlab"])  # imported by hy3dgen's mesh post-processors, which this path never runs
    os.makedirs(args.output, exist_ok=True)
    import PIL.Image
    from diffusers.utils.torch_utils import randn_tensor
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
    from hy3dgen.shapegen.models import ShapeVAE
    from hy3dgen.shapegen.pipelines import retrieve_timesteps

    gen = torch.Generator("cpu").manual_seed(1234)
    points = (torch.rand(1, NUM_POINTS, 3, generator=gen) * 2 - 1) * 1.01
    meta = []
    for name, repo, subfolder, inputs, turbo_vae in VARIANTS:
        pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(repo, subfolder=subfolder)  # float16 on CUDA
        device, dtype = pipe.device, pipe.dtype
        distilled = bool(getattr(pipe.model, "guidance_embed", False))
        turbo = type(pipe.scheduler).__name__.startswith("Consistency")
        steps = args.steps or (5 if turbo else 50)
        vae2 = ShapeVAE.from_pretrained(repo, subfolder=turbo_vae, device=device, dtype=dtype) if turbo_vae else None
        for case, item in enumerate(inputs[:args.cases]):
            print(f"[{name} {case}] {item}", flush=True)
            if isinstance(item, dict):
                image = {k: PIL.Image.open(os.path.join(ref, p)).convert("RGBA") for k, p in item.items()}
            else:
                image = PIL.Image.open(os.path.join(ref, item)).convert("RGBA")
            with torch.no_grad():
                cond_inputs = pipe.prepare_image(image)
                img = cond_inputs.pop("image")
                cond = pipe.encode_cond(image=img, additional_cond_inputs=cond_inputs, do_classifier_free_guidance=not distilled,
                                        dual_guidance=False)
                out = {"image": t(img), "cond": t(cond["main"][:1])}
                generator = torch.Generator(device).manual_seed(SEED + case)
                noise = randn_tensor((1, *pipe.vae.latent_shape), generator=generator, device=device, dtype=dtype)
                out["noise"] = t(noise)
                guidance = torch.tensor([GUIDANCE], device=device, dtype=dtype) if distilled else None
                x = noise if distilled else torch.cat([noise] * 2)
                ts = torch.tensor([TIMESTEP] * x.shape[0], device=device, dtype=dtype)
                out["velocity"], out["timestep"] = t(pipe.model(x, ts, cond, guidance=guidance)), torch.tensor(TIMESTEP)

                # the original's loop of Hunyuan3DDiTFlowMatchingPipeline.__call__, keeping the latents early on
                timesteps, _ = retrieve_timesteps(pipe.scheduler, steps, device, sigmas=np.linspace(0, 1, steps))
                latents = noise.clone()
                for i, step_t in enumerate(timesteps):
                    x = latents if distilled else torch.cat([latents] * 2)
                    timestep = step_t.expand(x.shape[0]).to(latents.dtype) / pipe.scheduler.config.num_train_timesteps
                    pred = pipe.model(x, timestep, cond, guidance=guidance)
                    if not distilled:
                        c, u = pred.chunk(2)
                        pred = u + GUIDANCE * (c - u)
                    latents = pipe.scheduler.step(pred, step_t, latents).prev_sample
                    if i + 1 == EARLY_STEPS:
                        out["latents_early"] = t(latents)
                out["latents"] = t(latents)
                check = pipe(image=image, num_inference_steps=steps, guidance_scale=GUIDANCE, output_type="latent",
                             generator=torch.Generator(device).manual_seed(SEED + case), enable_pbar=False)
                out["latents_call"] = t(check)
                for key, vae in (("logits", pipe.vae), ("logits_turbo_vae", vae2)):
                    if vae is None:
                        continue
                    decoded = vae(1.0 / vae.scale_factor * latents)
                    logits = torch.cat([vae.geo_decoder(queries=points[:, s:s + 8000].to(device, dtype), latents=decoded)
                                        for s in range(0, NUM_POINTS, 8000)], dim=1)
                    out[key] = t(logits[..., 0].float())
                out["points"] = t(points)
            save_file(out, os.path.join(args.output, f"{name}_{case}.safetensors"))
            meta.append({"variant": name, "case": case, "image": item, "seed": SEED + case, "steps": steps,
                         "guidance_scale": GUIDANCE, "distilled": distilled, "turbo": turbo, "dtype": str(dtype)})
        del pipe, vae2
        torch.cuda.empty_cache()
    with open(os.path.join(args.output, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("wrote", args.output, "- peak VRAM", torch.cuda.max_memory_allocated() // 2**20, "MiB")


if __name__ == "__main__":
    main()
