"""Write TRELLIS.2 parity fixtures. Run this with the REFERENCE environment, not with sculptors installed.

    python tests/parity/make_trellis2_fixtures.py --reference /path/to/TRELLIS.2 --device cuda

Reference environment: a clone of https://github.com/microsoft/TRELLIS.2 plus torch, torchvision,
transformers (with DINOv3), easydict, tqdm, pillow, and access to the gated DINOv3 weights. The
structure stage is dense and runs anywhere (``--stages structure``); the later stages need the
original's CUDA extensions.

For each of 5 fixed example images it stores what the original code produces at every stage.
Structure stage: the preprocessed image, the image tokens, one call of the flow model on stored
noise, the latent early in and at the end of sampling, the occupancy logits and the voxel coordinates.
Shape stage (``--stages structure,shape``): the 512 latent, the upsampled coordinates, the 1024
latent, the decoder's raw output with its subdivisions, and the mesh. Texture stage
(``...,texture``): the texture latent and the decoded PBR voxels. Every sampling starts from stored noise.
"""

import argparse
import json
import os
import subprocess
import sys

import torch
from PIL import Image
from safetensors.torch import save_file

REPO, DECODER_REPO = "microsoft/TRELLIS.2-4B", "microsoft/TRELLIS-image-large"
EARLY_STEPS = 3
TIMESTEP = 700.0


def _stub_missing(roots) -> None:
    """Let ``import root.anything`` succeed for packages that are not installed.

    The original imports its CUDA extensions at module level, also in files the dense stage never runs.
    """
    import importlib.abc
    import importlib.machinery
    import importlib.util
    import types
    from unittest import mock

    missing = {r for r in roots if importlib.util.find_spec(r) is None}

    class Stub(types.ModuleType):
        __path__: list = []

        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            return mock.MagicMock()

    class Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in missing:
                return importlib.machinery.ModuleSpec(name, self, is_package=True)

        def create_module(self, spec):
            return Stub(spec.name)

        def exec_module(self, module):
            pass

    sys.meta_path.insert(0, Finder())


def _attention_through_pytorch() -> None:
    """Route the original's xformers attention calls to PyTorch's scaled_dot_product_attention.

    xformers 0.0.30 sends half-precision attention to a flash-attention kernel that is not built for
    every GPU ("no kernel image is available" on an RTX PRO 6000). The fixtures hold one shape per
    call, so the block-diagonal mask of the sparse attention is a single block: plain attention.
    """
    import torch.nn.functional as F
    import xformers.ops as xops

    blocks = {}
    from_seqlens = xops.fmha.BlockDiagonalMask.from_seqlens

    def record(q_seqlen, kv_seqlen=None, *a, **k):
        mask = from_seqlens(q_seqlen, kv_seqlen, *a, **k)
        blocks[id(mask)] = len(q_seqlen)
        return mask

    def attention(q, k, v, attn_bias=None, **_):  # (B, L, H, C)
        assert attn_bias is None or blocks.pop(id(attn_bias)) == 1, "one sequence per call expected"
        blocks.clear()
        return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)

    xops.fmha.BlockDiagonalMask.from_seqlens = staticmethod(record)
    xops.memory_efficient_attention = attention


def _chunk_explicit_conv(budget: int = 2 << 30) -> None:
    """Replace FlexGEMM's explicit submanifold convolution by the same im2col + addmm over blocks of rows."""
    from flex_gemm.ops.spconv.submanifold_conv3d import SubMConv3dFunction

    def forward(feats, neighbor_cache, weight, bias=None):
        n, (co, kw, kh, kd, ci) = feats.shape[0], weight.shape
        v = kw * kh * kd
        neighbor_map = neighbor_cache["neighbor_map"]
        w = weight.view(co, v * ci).transpose(0, 1)
        out = torch.empty(n, co, device=feats.device, dtype=feats.dtype)
        rows = max(1, budget // (v * ci * feats.element_size()))
        for start in range(0, n, rows):
            idx = neighbor_map[start:start + rows].reshape(-1)
            mask = idx != 0xFFFFFFFF
            im2col = torch.zeros(idx.shape[0], ci, device=feats.device, dtype=feats.dtype)
            im2col[mask] = feats[idx.long()[mask]]
            im2col = im2col.view(-1, v * ci)
            out[start:start + rows] = torch.addmm(bias, im2col, w) if bias is not None else torch.mm(im2col, w)
        return out

    SubMConv3dFunction._sparse_submanifold_conv_forward = staticmethod(forward)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", required=True, help="path to the TRELLIS.2 clone")
    parser.add_argument("--output", default=os.path.expanduser("~/.cache/sculptors/parity/trellis2"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps")
    parser.add_argument("--dtype", default="float32", choices=["float32", "native"],
                        help="float32 for every weight, or the released mix (bfloat16 / float16 transformer and conv blocks)")
    parser.add_argument("--stages", default="structure", help="comma separated: structure, shape, texture")
    parser.add_argument("--max-num-tokens", type=int, default=49152)
    parser.add_argument("--conv-algorithm", help="FlexGEMM algorithm for the original's sparse convolution. explicit_gemm is its "
                        "plain PyTorch one, for machines where its Triton kernels do not compile; explicit_gemm_chunked is "
                        "the same arithmetic done here a block of rows at a time, because the original needs the whole "
                        "(voxels x 27 x channels) matrix at once, tens of GB at resolution 1024")
    parser.add_argument("--attention", choices=["sdpa"], help="sdpa: compute the original's xformers attention calls with "
                        "PyTorch instead, for GPUs the xformers half-precision kernels are not built for")
    parser.add_argument("--commit", help="reference commit, when the clone has no .git")
    args = parser.parse_args()

    device = args.device
    if not torch.cuda.is_available():  # the original hard-codes .cuda() and defaults to CUDA-only attention and convolution
        os.environ.setdefault("ATTN_BACKEND", "sdpa")
        os.environ.setdefault("SPARSE_CONV_BACKEND", "none")
        torch.Tensor.cuda = lambda self, *a, **k: self.to(device)
        _stub_missing(("cumesh", "flex_gemm", "o_voxel", "nvdiffrast", "utils3d", "kornia", "cv2", "trimesh", "imageio"))
    sys.path.insert(0, args.reference)
    if args.attention == "sdpa":
        _attention_through_pytorch()
    from trellis2 import models
    from trellis2.modules.image_feature_extractor import DinoV3FeatureExtractor
    from trellis2.pipelines import samplers
    from trellis2.pipelines.trellis2_image_to_3d import Trellis2ImageTo3DPipeline
    from huggingface_hub import hf_hub_download

    with open(hf_hub_download(REPO, "pipeline.json")) as f:
        config = json.load(f)["args"]
    pipe = Trellis2ImageTo3DPipeline()  # only for its preprocess_image; inputs have alpha, so no background remover
    pipe.low_vram = False
    encoder = DinoV3FeatureExtractor(**config["image_cond_model"]["args"])
    encoder.to(device)
    flow = models.from_pretrained(f"{REPO}/{config['models']['sparse_structure_flow_model']}").eval().to(device)
    decoder = models.from_pretrained(config["models"]["sparse_structure_decoder"]).eval().to(device)
    if args.dtype == "float32":
        flow.convert_to(torch.float32)
        decoder.convert_to_fp32()
    sampler = getattr(samplers, config["sparse_structure_sampler"]["name"])(**config["sparse_structure_sampler"]["args"])
    params = config["sparse_structure_sampler"]["params"]
    stages = args.stages.split(",")
    later = {}
    if "shape" in stages:
        from trellis2.models.sc_vaes.sparse_unet_vae import SparseUnetVaeDecoder
        from trellis2.modules import sparse as sp

        if args.conv_algorithm:
            from trellis2.modules.sparse.conv import config as conv_config

            conv_config.FLEX_GEMM_ALGO = args.conv_algorithm.replace("_chunked", "")
            if args.conv_algorithm == "explicit_gemm_chunked":
                _chunk_explicit_conv()

        names = ["shape_slat_flow_model_512", "shape_slat_flow_model_1024", "shape_slat_decoder"]
        names += ["tex_slat_flow_model_1024", "tex_slat_decoder"] if "texture" in stages else []
        for name in names:  # kept on the CPU and moved to the device while in use
            model = models.from_pretrained(f"{REPO}/{config['models'][name]}").eval()
            if args.dtype == "float32":
                model.convert_to(torch.float32) if hasattr(model, "convert_to") else model.convert_to_fp32()
                model.dtype = torch.float32  # the sparse decoders' convert_to_fp32 leaves their working dtype at float16
            later[name] = model
        shape_sampler = getattr(samplers, config["shape_slat_sampler"]["name"])(**config["shape_slat_sampler"]["args"])
        tex_sampler = getattr(samplers, config["tex_slat_sampler"]["name"])(**config["tex_slat_sampler"]["args"])
        shape_params, tex_params = config["shape_slat_sampler"]["params"], config["tex_slat_sampler"]["params"]

    def on_device(name):
        import contextlib

        @contextlib.contextmanager
        def ctx():
            model = later[name].to(device)
            try:
                yield model
            finally:
                model.cpu()
                torch.cuda.empty_cache()
        return ctx()

    def normal(shape, seed):
        return torch.randn(*shape, generator=torch.Generator().manual_seed(seed)).to(device)

    def stats(name):
        n = config[name]
        return torch.tensor(n["mean"])[None].to(device), torch.tensor(n["std"])[None].to(device)

    def cpu(t):
        return t.detach().cpu().contiguous()

    os.makedirs(args.output, exist_ok=True)
    folder = os.path.join(args.reference, "assets", "example_image")
    images = sorted(os.listdir(folder))[:5]
    for i, name in enumerate(images):
        image = Image.open(os.path.join(folder, name))
        image.save(os.path.join(args.output, f"input_{i}.png"))
        prepared = pipe.preprocess_image(image)
        prepared.save(os.path.join(args.output, f"prepared_{i}.png"))
        with torch.no_grad():
            encoder.image_size = 512
            cond = encoder([prepared])
            noise = torch.randn(1, flow.in_channels, *[flow.resolution] * 3, generator=torch.Generator().manual_seed(i)).to(device)
            flow_out = flow(noise, torch.tensor([TIMESTEP], device=device), cond)
            out = sampler.sample(flow, noise, cond=cond, neg_cond=torch.zeros_like(cond), **params, verbose=False)
            logits = decoder(out.samples)
            coords32 = torch.argwhere(torch.nn.functional.max_pool3d((logits > 0).float(), 2, 2, 0) > 0.5)[:, [0, 2, 3, 4]].int()
        save_file({k: v.detach().float().cpu().contiguous() for k, v in dict(
            cond_512=cond, noise=noise, flow_out=flow_out, latents_early=out.pred_x_t[EARLY_STEPS - 1], latents=out.samples,
            occupancy_logits=logits).items()} | {"coords_32": coords32.cpu().contiguous()},
            os.path.join(args.output, f"structure_{i}.safetensors"))
        print(f"case {i} ({name[:12]}): {int((logits > 0).sum())} occupied of 64^3, {coords32.shape[0]} voxels at 32^3", flush=True)
        if "shape" not in stages:
            continue

        # -- shape: 512 latent on the 32^3 voxels, upsample, 1024 latent, decode --
        with torch.no_grad():
            encoder.image_size = 1024
            cond_hr = encoder([prepared])
            neg, neg_hr = torch.zeros_like(cond), torch.zeros_like(cond_hr)
            mean, std = stats("shape_slat_normalization")
            noise_lr = normal((coords32.shape[0], 32), 100 + i)
            x = sp.SparseTensor(feats=noise_lr, coords=coords32)
            with on_device("shape_slat_flow_model_512") as flow_lr:
                flow_out_lr = flow_lr(x, torch.tensor([TIMESTEP], device=device), cond).feats
                out = shape_sampler.sample(flow_lr, x, cond=cond, neg_cond=neg, **shape_params, verbose=False)
            slat_lr = out.samples * std + mean
            with on_device("shape_slat_decoder") as dec:
                hr_coords = dec.upsample(slat_lr, upsample_times=4)
            resolution = 1024
            while True:  # as sample_shape_slat_cascade: lower the resolution until the tokens fit
                quant = torch.cat([hr_coords[:, :1], ((hr_coords[:, 1:] + 0.5) / 512 * (resolution // 16)).int()], dim=1)
                coords_hr = quant.unique(dim=0)
                if coords_hr.shape[0] < args.max_num_tokens or resolution == 1024:
                    break
                resolution -= 128
            noise_hr = normal((coords_hr.shape[0], 32), 200 + i)
            x = sp.SparseTensor(feats=noise_hr, coords=coords_hr)
            with on_device("shape_slat_flow_model_1024") as flow_hr:
                flow_out_hr = flow_hr(x, torch.tensor([TIMESTEP], device=device), cond_hr).feats
                out_hr = shape_sampler.sample(flow_hr, x, cond=cond_hr, neg_cond=neg_hr, **shape_params, verbose=False)
            slat = out_hr.samples * std + mean
            with on_device("shape_slat_decoder") as dec:
                dec.set_resolution(resolution)
                raw, subs = SparseUnetVaeDecoder.forward(dec, slat, return_subs=True)
                meshes, _ = dec(slat, return_subs=True)
            mesh = meshes[0]
        tensors = dict(
            cond_1024=cpu(cond_hr.float()), noise_lr=cpu(noise_lr), flow_out_lr=cpu(flow_out_lr.float()),
            slat_lr_early=cpu(out.pred_x_t[EARLY_STEPS - 1].feats.float()), slat_lr=cpu(slat_lr.feats.float()),
            upsampled_coords=cpu(hr_coords), coords_hr=cpu(coords_hr), noise_hr=cpu(noise_hr), flow_out_hr=cpu(flow_out_hr.float()),
            slat_hr_early=cpu(out_hr.pred_x_t[EARLY_STEPS - 1].feats.float()), slat_hr=cpu(slat.feats.float()),
            decoded=cpu(raw.feats.half()), decoded_coords=cpu(raw.coords),
            mesh_vertices=cpu(mesh.vertices.float()), mesh_faces=cpu(mesh.faces.int()), resolution=torch.tensor([resolution]))
        tensors.update({f"subdivision_{k}": cpu(sub.feats.half()) for k, sub in enumerate(subs)})
        tensors.update({f"subdivision_coords_{k}": cpu(sub.coords) for k, sub in enumerate(subs)})
        save_file(tensors, os.path.join(args.output, f"shape_{i}.safetensors"))
        print(f"  shape: {coords_hr.shape[0]} tokens at {resolution}, {raw.feats.shape[0]} voxels, {mesh.faces.shape[0]} faces", flush=True)
        if "texture" not in stages:
            continue

        # -- texture: latent on the same voxels, conditioned on the shape latent --
        with torch.no_grad():
            tmean, tstd = stats("tex_slat_normalization")
            shape_cond = (slat - mean) / std
            noise_tex = normal((coords_hr.shape[0], 32), 300 + i)
            x = shape_cond.replace(feats=noise_tex)
            with on_device("tex_slat_flow_model_1024") as flow_tex:
                flow_out_tex = flow_tex(x, torch.tensor([TIMESTEP], device=device), cond_hr, concat_cond=shape_cond).feats
                out_tex = tex_sampler.sample(flow_tex, x, concat_cond=shape_cond, cond=cond_hr, neg_cond=neg_hr, **tex_params, verbose=False)
            tex_slat = out_tex.samples * tstd + tmean
            with on_device("tex_slat_decoder") as dec:
                voxels = dec(tex_slat, guide_subs=subs) * 0.5 + 0.5
        save_file(dict(noise=cpu(noise_tex), flow_out=cpu(flow_out_tex.float()), slat_early=cpu(out_tex.pred_x_t[EARLY_STEPS - 1].feats.float()),
                       slat=cpu(tex_slat.feats.float()), voxels=cpu(voxels.feats.half()), voxel_coords=cpu(voxels.coords)),
                  os.path.join(args.output, f"texture_{i}.safetensors"))
        print(f"  texture: {voxels.feats.shape[0]} voxels, mean base colour {voxels.feats[:, :3].float().mean().item():.3f}", flush=True)

    import transformers

    commit = args.commit or subprocess.run(["git", "-C", args.reference, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    with open(os.path.join(args.output, "meta.json"), "w") as f:
        json.dump({"reference_commit": commit, "repo": REPO, "device": device, "dtype": args.dtype, "stages": stages, "conv_algorithm": args.conv_algorithm, "attention": args.attention,
                   "timestep": TIMESTEP, "early_steps": EARLY_STEPS, "structure_sampler": params,
                   "shape_sampler": config["shape_slat_sampler"]["params"], "texture_sampler": config["tex_slat_sampler"]["params"],
                   "shape_normalization": config["shape_slat_normalization"], "texture_normalization": config["tex_slat_normalization"],
                   "image_encoder": config["image_cond_model"]["args"]["model_name"], "torch": torch.__version__,
                   "transformers": transformers.__version__, "images": images}, f, indent=2)


if __name__ == "__main__":
    main()
