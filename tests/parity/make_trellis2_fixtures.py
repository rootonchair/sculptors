"""Write TRELLIS.2 parity fixtures. Run this with the REFERENCE environment, not with sculptors installed.

    python tests/parity/make_trellis2_fixtures.py --reference /path/to/TRELLIS.2 --device cuda

Reference environment: a clone of https://github.com/microsoft/TRELLIS.2 plus torch, torchvision,
transformers (with DINOv3), easydict, tqdm, pillow, and access to the gated DINOv3 weights. The
structure stage is dense and runs anywhere (``--stages structure``); the later stages need the
original's CUDA extensions.

For each of 5 fixed example images it stores what the original code produces at every stage.
Structure stage: the preprocessed image, the image tokens, one call of the flow model on stored
noise, the latent early in and at the end of sampling, the occupancy logits and the voxel coordinates.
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", required=True, help="path to the TRELLIS.2 clone")
    parser.add_argument("--output", default=os.path.expanduser("~/.cache/sculptors/parity/trellis2"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps")
    parser.add_argument("--dtype", default="float32", choices=["float32", "native"],
                        help="float32 for every weight, or the released mix (bfloat16 / float16 transformer and conv blocks)")
    parser.add_argument("--stages", default="structure")
    parser.add_argument("--commit", help="reference commit, when the clone has no .git")
    args = parser.parse_args()

    device = args.device
    if not torch.cuda.is_available():  # the original hard-codes .cuda() and defaults to CUDA-only attention and convolution
        os.environ.setdefault("ATTN_BACKEND", "sdpa")
        os.environ.setdefault("SPARSE_CONV_BACKEND", "none")
        torch.Tensor.cuda = lambda self, *a, **k: self.to(device)
        _stub_missing(("cumesh", "flex_gemm", "o_voxel", "nvdiffrast", "utils3d", "kornia", "cv2", "trimesh", "imageio"))
    sys.path.insert(0, args.reference)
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

    import transformers

    commit = args.commit or subprocess.run(["git", "-C", args.reference, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    with open(os.path.join(args.output, "meta.json"), "w") as f:
        json.dump({"reference_commit": commit, "repo": REPO, "device": device, "dtype": args.dtype, "stages": args.stages.split(","),
                   "timestep": TIMESTEP, "early_steps": EARLY_STEPS, "structure_sampler": params,
                   "image_encoder": config["image_cond_model"]["args"]["model_name"], "torch": torch.__version__,
                   "transformers": transformers.__version__, "images": images}, f, indent=2)


if __name__ == "__main__":
    main()
