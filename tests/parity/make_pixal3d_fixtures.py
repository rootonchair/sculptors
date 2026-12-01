"""Write Pixal3D parity fixtures. Run this with the REFERENCE environment, not with sculptors installed.

    python tests/parity/make_pixal3d_fixtures.py --reference /path/to/Pixal3D --dtype native

Reference environment: the one of ``make_trellis2_fixtures.py`` (TRELLIS.2's CUDA extensions) plus
``natten==0.21.0``, a clone of https://github.com/TencentARC/Pixal3D and of https://github.com/valeoai/NAF
reachable through ``torch.hub``. It needs a CUDA device: the original hard-codes it.

For each of 5 example images that carry an alpha channel, with a fixed field of view instead of the
original's MoGe-2 estimate, it stores what the original produces at every stage: the global tokens and
the features projected onto the voxels, one call of each flow model on stored noise, and the latent early
in and at the end of each sampling. The NAF upsampler's output is also stored at 4096 pixels of one map.
Decoding is not stored: the decoders are TRELLIS.2's, file for file.
"""

import argparse
import contextlib
import gc
import json
import os
import subprocess
import sys

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file

REPO = "TencentARC/Pixal3D"
EARLY_STEPS = 3
TIMESTEP = 700.0
IMAGES = ["1_img.png", "21_img.png", "9_img.png", "5_img.webp", "4_img.png"]
FOVS = [0.8575560450553894, 0.35, 0.6, 1.0, 0.5]  # radians; the first is the original's default
TYPES = ["1024_cascade", "1024_cascade", "1024_cascade", "1024_cascade", "1536_cascade"]
ENCODER = "camenduru/dinov3-vitl16-pretrain-lvd1689m"  # the mirror the original's inference.py loads
COND_CONFIGS = {  # as in the original's inference.py
    "ss": dict(model_name=ENCODER, image_size=512, grid_resolution=16),
    "shape_512": dict(model_name=ENCODER, image_size=512, grid_resolution=32, use_naf_upsample=True, naf_target_size=512),
    "shape_1024": dict(model_name=ENCODER, image_size=1024, grid_resolution=64, use_naf_upsample=True, naf_target_size=512),
    "tex_1024": dict(model_name=ENCODER, image_size=1024, grid_resolution=64, use_naf_upsample=True, naf_target_size=1024),
}


def distance_from_fov(camera_angle_x: float, mesh_scale: float = 1.0, image_resolution: int = 512) -> float:
    """The original's ``distance_from_fov`` for the grid corner (-1, 0, 0) and the image's left edge."""
    rotation = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    gp = torch.tensor([-1.0, 0.0, 0.0]) @ rotation.T
    gp = gp / mesh_scale / 2
    f_pixels = float((16.0 / torch.tan(torch.tensor(camera_angle_x / 2.0)) * image_resolution / 32.0).item())
    return float(f_pixels * gp[0].item() / (0.0 - image_resolution / 2.0) - gp[1].item())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", required=True, help="path to the Pixal3D clone")
    parser.add_argument("--output", default=os.path.expanduser("~/.cache/sculptors/parity/pixal3d"))
    parser.add_argument("--dtype", default="float32", choices=["float32", "native"],
                        help="float32 for every weight, or the released mix (bfloat16 flow blocks, float16 decoder blocks)")
    parser.add_argument("--max-num-tokens", type=int, default=49152)
    parser.add_argument("--weights", default=REPO, help="the original repo: Hub id or a local copy")
    parser.add_argument("--cases", type=int, default=5)
    parser.add_argument("--commit", help="reference commit, when the clone has no .git")
    args = parser.parse_args()

    device = "cuda"
    os.environ["ATTN_BACKEND"] = os.environ["SPARSE_ATTN_BACKEND"] = "sdpa"  # as for the TRELLIS.2 fixtures
    sys.path.insert(0, args.reference)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from make_trellis2_fixtures import _chunk_explicit_conv

    from pixal3d.modules import sparse as sp
    from pixal3d.modules.sparse.conv import config as conv_config
    from pixal3d.pipelines import rembg
    from pixal3d.pipelines.pixal3d_image_to_3d import Pixal3DImageTo3DPipeline
    from pixal3d.trainers.flow_matching.mixins.image_conditioned_proj import DinoV3ProjFeatureExtractor

    conv_config.FLEX_GEMM_ALGO = "explicit_gemm"  # FlexGEMM's plain PyTorch algorithm, done a block of rows at a time
    _chunk_explicit_conv()
    rembg.BiRefNet = lambda **kwargs: None  # the inputs have alpha: the (gated) background remover is never called
    from pixal3d import models as reference_models

    Pixal3DImageTo3DPipeline.model_names_to_load = []  # models are loaded one at a time below, to keep host memory low
    pipe = Pixal3DImageTo3DPipeline.from_pretrained(args.weights)
    pipe.low_vram, pipe._device = True, torch.device(device)
    encoder = naf = None
    for key, cond_config in COND_CONFIGS.items():  # one DINOv3 and one NAF shared by the four extractors
        model = DinoV3ProjFeatureExtractor(**cond_config).eval()
        encoder = encoder or model.model
        model.model = encoder
        if cond_config.get("use_naf_upsample"):
            if naf is None:
                model._load_naf()
                naf = model.naf_model
            model.naf_model = naf
        setattr(pipe, f"image_cond_model_{key}", model)
    config = pipe._pretrained_args

    class Models:
        def __getitem__(self, name):
            path = config["models"][name]
            model = reference_models.from_pretrained(f"{args.weights}/{path}").eval()
            if args.dtype == "float32":
                model.convert_to(torch.float32) if hasattr(model, "convert_to") else model.convert_to_fp32()
                model.dtype = torch.float32  # the sparse decoders' convert_to_fp32 leaves their working dtype at float16
            return model

    models = Models()

    @contextlib.contextmanager
    def on_device(model):
        model.to(device)
        try:
            yield model
        finally:
            model._modules.clear()  # frees the weights whoever still holds the model
            model._parameters.clear()
            model._buffers.clear()
            gc.collect()
            torch.cuda.empty_cache()

    def normal(shape, seed):
        return torch.randn(*shape, generator=torch.Generator().manual_seed(seed)).to(device)

    def stats(name):
        n = config[name]
        return torch.tensor(n["mean"])[None].to(device), torch.tensor(n["std"])[None].to(device)

    def cpu(t):
        return t.detach().float().cpu().contiguous()

    t700 = torch.tensor([TIMESTEP], device=device)
    os.makedirs(args.output, exist_ok=True)
    folder = os.path.join(args.reference, "assets", "images")
    cameras = []
    for i, name in enumerate(IMAGES[:args.cases]):
        image = Image.open(os.path.join(folder, name))
        image.save(os.path.join(args.output, f"input_{i}.png"))
        prepared = pipe.preprocess_image(image)
        prepared.save(os.path.join(args.output, f"prepared_{i}.png"))
        camera = dict(camera_angle_x=FOVS[i], distance=distance_from_fov(FOVS[i]), mesh_scale=1.0)
        cameras.append(camera)
        with torch.no_grad():
            # -- structure --
            cond = pipe.get_proj_cond_ss([prepared], **camera)
            flow = models["sparse_structure_flow_model"]
            noise = torch.randn(1, flow.in_channels, *[flow.resolution] * 3, generator=torch.Generator().manual_seed(i)).to(device)
            params = config["sparse_structure_sampler"]["params"]
            with on_device(flow):
                flow_out = flow(noise, t700, cond["cond"])
                out = pipe.sparse_structure_sampler.sample(flow, noise, **cond, **params, verbose=False)
            with on_device(models["sparse_structure_decoder"]) as decoder:
                logits = decoder(out.samples)
            coords32 = torch.argwhere(torch.nn.functional.max_pool3d((logits > 0).float(), 2, 2, 0) > 0.5)[:, [0, 2, 3, 4]].int()
            tensors = dict(global_512=cpu(cond["cond"]["global"]), proj_ss=cpu(cond["cond"]["proj"]), noise_ss=cpu(noise),
                           flow_out_ss=cpu(flow_out), latents_ss_early=cpu(out.pred_x_t[EARLY_STEPS - 1]), latents_ss=cpu(out.samples),
                           occupancy_logits=cpu(logits), coords_32=coords32.cpu().contiguous())
            print(f"case {i} ({name}): fov {FOVS[i]:.3f}, distance {camera['distance']:.4f}, {coords32.shape[0]} voxels at 32^3", flush=True)

            # -- the upsampler alone: its 512^2 map at 4096 pixels, the image corners among them --
            extractor = pipe.image_cond_model_shape_512.to(device)
            pixels = np.asarray(prepared.resize((512, 512), Image.LANCZOS).convert("RGB")).astype(np.float32) / 255
            pixels = torch.from_numpy(pixels).permute(2, 0, 1)[None].to(device)
            patches = extractor.extract_features(extractor.transform(pixels))[:, 5:].reshape(1, 32, 32, -1).permute(0, 3, 1, 2)
            dense = extractor.naf_model(pixels, patches, (512, 512))
            where = torch.randint(0, 512, (4096, 2), generator=torch.Generator().manual_seed(400 + i))
            where[:4] = torch.tensor([[0, 0], [0, 511], [511, 0], [511, 511]])
            tensors.update(patches_512=cpu(patches), naf_pixels=where.contiguous(), naf_values=cpu(dense[0][:, where[:, 0], where[:, 1]].T))
            del dense
            extractor.cpu()

            # -- shape at 512 --
            mean, std = stats("shape_slat_normalization")
            shape_params = config["shape_slat_sampler"]["params"]
            cond_lr = pipe.get_proj_cond_shape(pipe.image_cond_model_shape_512, [prepared], coords32, **camera)
            noise_lr = normal((coords32.shape[0], 32), 100 + i)
            x = sp.SparseTensor(feats=noise_lr, coords=coords32)
            with on_device(models["shape_slat_flow_model_512"]) as flow_lr:
                flow_out_lr = flow_lr(x, t700, cond_lr["cond"]).feats
                out = pipe.shape_slat_sampler.sample(flow_lr, x, **cond_lr, **shape_params, verbose=False)
            slat_lr = out.samples * std + mean
            with on_device(models["shape_slat_decoder"]) as dec:
                dec.low_vram = True
                fine = dec.upsample(slat_lr, upsample_times=4)
                dec.low_vram = False
            resolution = int(TYPES[i].split("_")[0])
            while True:  # as in the original's run()
                grid = resolution // 16
                quant = torch.cat([fine[:, :1], ((fine[:, 1:] + 0.5) / 512 * (grid - 1)).round().int()], dim=1)
                coords_hr = quant.unique(dim=0)
                if coords_hr.shape[0] < args.max_num_tokens or resolution == 1024:
                    break
                resolution -= 128
            grid = resolution // 16
            tensors.update(proj_512=cpu(cond_lr["cond"]["proj"].feats), noise_lr=cpu(noise_lr), flow_out_lr=cpu(flow_out_lr),
                           slat_lr_early=cpu(out.pred_x_t[EARLY_STEPS - 1].feats), slat_lr=cpu(slat_lr.feats),
                           upsampled_coords=fine.cpu().contiguous(), coords_hr=coords_hr.cpu().contiguous(),
                           resolution=torch.tensor([resolution]))
            del cond_lr

            # -- shape at the final resolution --
            cond_hr = pipe.get_proj_cond_shape(pipe.image_cond_model_shape_1024, [prepared], coords_hr, **camera,
                                               grid_resolution_override=grid)
            noise_hr = normal((coords_hr.shape[0], 32), 200 + i)
            x = sp.SparseTensor(feats=noise_hr, coords=coords_hr)
            with on_device(models["shape_slat_flow_model_1024"]) as flow_hr:
                flow_out_hr = flow_hr(x, t700, cond_hr["cond"]).feats
                out_hr = pipe.shape_slat_sampler.sample(flow_hr, x, **cond_hr, **shape_params, verbose=False)
            slat = out_hr.samples * std + mean
            tensors.update(global_1024=cpu(cond_hr["cond"]["global"]), proj_1024=cpu(cond_hr["cond"]["proj"].feats), noise_hr=cpu(noise_hr),
                           flow_out_hr=cpu(flow_out_hr), slat_hr_early=cpu(out_hr.pred_x_t[EARLY_STEPS - 1].feats), slat_hr=cpu(slat.feats))
            del cond_hr
            print(f"  shape: {coords_hr.shape[0]} tokens at {resolution}", flush=True)

            # -- texture --
            tmean, tstd = stats("tex_slat_normalization")
            tex_params = config["tex_slat_sampler"]["params"]
            cond_tex = pipe.get_proj_cond_shape(pipe.image_cond_model_tex_1024, [prepared], slat.coords, **camera,
                                                grid_resolution_override=grid)
            shape_cond = (slat - mean) / std
            noise_tex = normal((coords_hr.shape[0], 32), 300 + i)
            x = shape_cond.replace(feats=noise_tex)
            with on_device(models["tex_slat_flow_model_1024"]) as flow_tex:
                flow_out_tex = flow_tex(x, t700, cond_tex["cond"], concat_cond=shape_cond).feats
                out_tex = pipe.tex_slat_sampler.sample(flow_tex, x, concat_cond=shape_cond, **cond_tex, **tex_params, verbose=False)
            tex_slat = out_tex.samples * tstd + tmean
            tensors.update(proj_tex=cpu(cond_tex["cond"]["proj"].feats), noise_tex=cpu(noise_tex), flow_out_tex=cpu(flow_out_tex),
                           slat_tex_early=cpu(out_tex.pred_x_t[EARLY_STEPS - 1].feats), slat_tex=cpu(tex_slat.feats))
            del cond_tex
        save_file(tensors, os.path.join(args.output, f"case_{i}.safetensors"))
        print(f"  texture latent: mean {float(tex_slat.feats.float().mean()):.4f}", flush=True)

    import natten
    import transformers

    commit = args.commit or subprocess.run(["git", "-C", args.reference, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    with open(os.path.join(args.output, "meta.json"), "w") as f:
        json.dump({"reference_commit": commit, "repo": REPO, "device": device, "dtype": args.dtype, "conv_algorithm": "explicit_gemm_chunked",
                   "attention": "sdpa", "timestep": TIMESTEP, "early_steps": EARLY_STEPS, "cameras": cameras, "pipeline_types": TYPES[:args.cases],
                   "structure_sampler": config["sparse_structure_sampler"]["params"], "shape_sampler": config["shape_slat_sampler"]["params"],
                   "texture_sampler": config["tex_slat_sampler"]["params"], "image_encoder": ENCODER, "torch": torch.__version__,
                   "transformers": transformers.__version__, "natten": natten.__version__, "images": IMAGES[:args.cases]}, f, indent=2)


if __name__ == "__main__":
    main()
