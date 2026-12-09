"""Write IDOL parity fixtures. Run this with the REFERENCE environment (the original ``idol`` package on the path),
not with sculptors installed.

    python tests/parity/make_idol_fixtures.py --reference /path/to/idol-sdk --weights /path/to/idol \
        --dinov3 /path/to/dinov3-vith16plus --flux2-vae /path/to/FLUX.2-dev --output ~/.cache/sculptors/parity/idol \
        [--extra-image /path/to/rgba.png] [--cases 1 --steps 3]

``--flux2-vae`` is a folder with the FLUX.2 VAE in ``vae/``. Reference environment: the original's requirements
(torch, transformers, diffusers, tensordict, plyfile), on CUDA. The pipeline runs as the original's
``from_pretrained`` builds it on CUDA, with its default ``optimize=True`` (``torch.compile``, batched guidance, TF32
and cuDNN attention while sampling; cuDNN attention is left out on torch < 2.8, where compiling it fails).

For each image it stores, stage by stage: the background remover's mask, the preprocessed image, the DINOv3 tokens,
the VAE's posterior mean and its tokens (drawn after ``torch.manual_seed(seed)``, as the original), the starting
noise, one guided transformer call, the latents after 3 steps and at the end of the original's own sampling, the
octree decoder's logits at fixed points, the anchors and the Gaussians.

The call and the sampling are stored twice: with the default (compiled) model, and with the original's eager model
under the same settings (real-valued rotary angles, TF32, guidance batched), which a faithful eager port matches to
the bit. The first image is also sampled with ``optimize=False`` (complex rotary angles, guidance in two passes, no
TF32), the original's path off CUDA: with the compiled run, the original's own spread. ``--cases 1 --steps 3`` is
the dry run.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from safetensors.torch import save_file

EXAMPLES = ["demo/examples/fig-fox.webp", "demo/examples/food-cupcake.webp", "demo/examples/fur-chesterfield.webp",
            "demo/examples/fig-knight.webp"]
SEED, TIMESTEP, EARLY_STEPS, NUM_GAUSSIANS, CFG = 42, 0.6, 3, 262144, 3.0


def t(x):
    return x.detach().cpu().contiguous()


class _Recorder(torch.nn.Module):
    """Wraps the denoiser to keep the conditional half of its input at one call: the latents after that many steps."""

    def __init__(self, model, call):
        super().__init__()
        self.model, self.call, self.count, self.kept = model, call, 0, None

    def forward(self, x, timestep, cond):
        if self.count == self.call:
            self.kept = (x["latent"][:1].clone(), x["camera"][:1].clone())
        self.count += 1
        return self.model(x, timestep, cond)

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.model, name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--reference", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--dinov3", required=True)
    parser.add_argument("--flux2-vae", required=True)
    parser.add_argument("--extra-image", default=None, help="an RGBA image, to exercise the alpha path")
    parser.add_argument("--output", required=True)
    parser.add_argument("--cases", type=int, default=None)
    parser.add_argument("--steps", type=int, default=50)
    args = parser.parse_args()
    ref = os.path.abspath(args.reference)
    sys.path.insert(0, ref)
    import PIL.Image
    from tensordict import TensorDict

    from idol import IdolPipeline
    from idol.camera import decode_camera
    from idol.models import OctreeProbabilityFixedlenDecoder
    from idol.sampler import sample_flow

    images = [os.path.join(ref, p) for p in EXAMPLES] + ([args.extra_image] if args.extra_image else [])
    images = images[:args.cases] if args.cases else images
    os.makedirs(args.output, exist_ok=True)
    pipe = IdolPipeline.from_pretrained(args.weights, device="cuda", image_encoders={"dinov3": args.dinov3, "flux2_vae": args.flux2_vae})
    eager = IdolPipeline.from_pretrained(args.weights, device="cuda", optimize=False,
                                         image_encoders={"dinov3": pipe.image_encoder.dinov3, "flux2_vae": pipe.image_encoder.flux2_vae})
    from idol.models import layers
    if tuple(int(v) for v in torch.__version__.split(".")[:2]) < (2, 8):
        # cuDNN attention under torch.compile fails a stride check on torch 2.7; it is a speed setting only
        pipe.cudnn_attention = False
    gen = torch.Generator("cpu").manual_seed(1234)
    octree_points = torch.rand(1, 512, 3, generator=gen)
    meta = []
    for case, path in enumerate(images):
        print(f"[{case}] {path}", flush=True)
        seed = SEED + case
        out = {}
        with torch.no_grad():
            image = PIL.Image.open(path)
            prepared = pipe.preprocess(image)
            # the remover's mask, as preprocess_image computes it (on the resized image), when it runs
            width, height = image.size
            scale = 1024 / min(width, height)
            resized = image.resize((max(1, int(round(width * scale))), max(1, int(round(height * scale)))), PIL.Image.LANCZOS)
            from idol.preprocess import has_real_alpha
            if not has_real_alpha(resized):
                out["mask"] = torch.from_numpy(np.array(pipe.background_remover.remove_background(resized.convert("RGB")).getchannel(3)))
            out["pixels"] = torch.from_numpy(np.array(prepared)).permute(2, 0, 1).contiguous()
            pixels = out["pixels"].float().div(255.0)[None].cuda()

            torch.manual_seed(seed)
            cond = pipe.image_encoder(pixels)
            out["dino_tokens"], out["vae_tokens"] = t(cond["feature1"]), t(cond["feature2"])
            vae = pipe.image_encoder.flux2_vae
            out["vae_mean"] = t(vae.encode(pixels.to(torch.bfloat16) * 2 - 1).latent_dist.mean)
            torch.manual_seed(seed)  # the posterior draw again, so the noise below is the pipeline's
            cond = pipe.image_encoder(pixels)
            noise = TensorDict({"latent": torch.randn(1, pipe.denoiser.q_token_length, pipe.denoiser.in_channels, device="cuda"),
                                "camera": torch.randn(1, 1, pipe.denoiser.cam_channels, device="cuda")}, batch_size=1, device="cuda")
            out["noise"], out["camera_noise"] = t(noise["latent"]), t(noise["camera"])
            neg = cond.apply(torch.zeros_like)

            with pipe._sampling_settings():
                both = pipe.denoiser(torch.cat([noise, noise]), torch.tensor([1000 * TIMESTEP] * 2, device="cuda", dtype=torch.float32),
                                     torch.cat([cond, neg]))
                out["velocity"], out["camera_velocity"] = t(both["latent"]), t(both["camera"])
                recorder = _Recorder(pipe.denoiser, EARLY_STEPS)
                sample = sample_flow(recorder, noise, cond=cond, neg_cond=neg, steps=args.steps, rescale_t=3.0, cfg_strength=CFG,
                                     verbose=False, batch_cfg=pipe.optimize)
            if recorder.kept is not None:
                out["latents_early"], out["camera_early"] = (t(x) for x in recorder.kept)
            out["latents"], out["camera"] = t(sample["latent"]), t(sample["camera"])

            # the eager model under the compiled run's settings: real-valued rotary angles, TF32, batched guidance
            for m in eager.denoiser.modules():
                if isinstance(m, layers.RePo3DRotaryEmbedding):
                    m.real_valued = True
            tf32 = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = True
            both = eager.denoiser(torch.cat([noise, noise]), torch.tensor([1000 * TIMESTEP] * 2, device="cuda", dtype=torch.float32),
                                  torch.cat([cond, neg]))
            out["velocity_eager"], out["camera_velocity_eager"] = t(both["latent"]), t(both["camera"])
            if case == 0:  # the whole sampling, keeping the latents after EARLY_STEPS
                recorder = _Recorder(eager.denoiser, EARLY_STEPS)
                sample_eager = sample_flow(recorder, noise, cond=cond, neg_cond=neg, steps=args.steps, rescale_t=3.0,
                                           cfg_strength=CFG, verbose=False, batch_cfg=True)
                out["latents_early_eager"], out["camera_early_eager"] = (t(v) for v in recorder.kept)
                out["latents_eager"], out["camera_eager"] = t(sample_eager["latent"]), t(sample_eager["camera"])
            else:  # the first steps only: sample_flow's loop, stopped after EARLY_STEPS
                ts = np.linspace(1, 0, args.steps + 1)
                ts = 3.0 * ts / (1 + (3.0 - 1) * ts)
                x = noise
                for i in range(min(EARLY_STEPS, args.steps)):
                    b2 = eager.denoiser(torch.cat([x, x]), torch.tensor([1000 * ts[i]] * 2, device="cuda", dtype=torch.float32),
                                        torch.cat([cond, neg]))
                    x = x - ((1 + CFG) * b2[:1] - CFG * b2[1:]) * (ts[i] - ts[i + 1])
                out["latents_early_eager"], out["camera_early_eager"] = t(x["latent"]), t(x["camera"])
            torch.backends.cuda.matmul.allow_tf32 = tf32
            if case == 0:  # the original off CUDA: complex rotary angles, guidance in two passes, no TF32
                for m in eager.denoiser.modules():
                    if isinstance(m, layers.RePo3DRotaryEmbedding):
                        m.real_valued = False
                spread = sample_flow(eager.denoiser, noise, cond=cond, neg_cond=neg, steps=args.steps, rescale_t=3.0,
                                     cfg_strength=CFG, verbose=False, batch_cfg=False)
                out["latents_offcuda"] = t(spread["latent"])

            # decoding, with the random state the pipeline has after sampling (sampling draws nothing)
            levels = torch.tensor([4, 256], device="cuda")
            out["octree_points"] = octree_points[0]
            out["octree_logits"] = t(torch.cat([pipe.decoder(octree_points.cuda(), levels[i:i + 1], sample["latent"]) for i in range(2)]))
            per_anchor = pipe.decoder_gs.rep_config["num_gaussians"]
            anchors = OctreeProbabilityFixedlenDecoder.sample(pipe.decoder, sample["latent"], num_points=NUM_GAUSSIANS // per_anchor,
                                                              level=pipe.config["max_voxel_level"])
            features = pipe.decoder_gs(anchors, sample["latent"])
            gaussian = pipe.decoder_gs.to_representation(anchors, features)[0]
            out["anchors"], out["features"] = t(anchors), t(features)
            for name in ("xyz", "features_dc", "scaling", "rotation", "opacity"):
                out[f"gaussian_{name}"] = t(getattr(gaussian, name))

            # the whole pipeline, to check that the steps above are its own
            full = pipe(image, seed=seed, steps=args.steps)
            out["pipeline_xyz"] = t(full.gaussian.xyz)
        save_file(out, os.path.join(args.output, f"case_{case}.safetensors"))
        meta.append({"image": os.path.relpath(path, ref) if path.startswith(ref) else os.path.basename(path), "seed": seed,
                     "steps": args.steps, "cfg_strength": CFG, "rescale_t": 3.0, "num_gaussians": NUM_GAUSSIANS,
                     "camera": decode_camera(sample["camera"][0, 0]), "pipeline_camera": full.camera,
                     "has_mask": "mask" in out, "optimize": pipe.optimize, "cudnn_attention": pipe.cudnn_attention})
    with open(os.path.join(args.output, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    import transformers, diffusers  # noqa: E401
    print("versions", torch.__version__, transformers.__version__, diffusers.__version__)
    print("wrote", args.output, "- peak VRAM", torch.cuda.max_memory_allocated() // 2**20, "MiB")


if __name__ == "__main__":
    main()
