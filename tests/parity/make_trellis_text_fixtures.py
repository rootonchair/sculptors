"""Write TRELLIS text-to-3D parity fixtures. Run this with the REFERENCE environment, not with sculptors installed.

    python tests/parity/make_trellis_text_fixtures.py --reference /path/to/TRELLIS --flexicubes /path/to/FlexiCubes

Reference environment: a clone of https://github.com/microsoft/TRELLIS, a clone of its FlexiCubes submodule
(https://github.com/MaxtirError/FlexiCubes), torch, spconv, transformers, easydict, tqdm and safetensors. The
original's attention goes through xformers; by default this script sends those calls to PyTorch's own attention,
so xformers is not needed (``--attention xformers`` uses the real one). Everything else the original imports at module level (open3d, kaolin, the renderers) is stubbed:
none of it runs on the way from a prompt to the mesh.

For each of 3 fixed prompts it stores what the original code produces at every stage: the text tokens, one call
of each flow model on stored noise, the latents early in and at the end of each sampling, the occupied voxels,
the mesh decoder's features and the extracted mesh. The noise is drawn the way ``pipeline.run(prompt, seed)``
draws it, and the staged result is checked against that call.

``--dtype native`` keeps the released half-precision blocks; ``float32`` casts the models up first.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys

import torch
from safetensors.torch import save_file

REPO = "microsoft/TRELLIS-text-xlarge"
PROMPTS = ["A chair looking like a avocado.", "A wooden treasure chest with golden trims.", "A small red robot with round eyes."]
EARLY_STEPS = 3
TIMESTEP = 700.0
MODELS = ("sparse_structure_flow_model", "sparse_structure_decoder", "slat_flow_model", "slat_decoder_mesh")


def _stub_missing(roots) -> None:
    """Let ``import root.anything`` succeed for packages that are not installed.

    The original imports its renderers and mesh tools at module level, also in files this script never runs.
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
    print("stubbed:", sorted(missing), flush=True)


def _attention_through_pytorch() -> None:
    """Route the original's xformers attention calls to PyTorch's scaled_dot_product_attention.

    xformers sends half-precision attention to a flash-attention kernel that is not built for every GPU ("no
    kernel image is available" on an RTX PRO 6000). A block-diagonal mask is attention within each block, so
    the blocks are run one after another.
    """
    import importlib.util
    import types

    import torch.nn.functional as F

    if importlib.util.find_spec("xformers") is None:  # not installed: the two names the original uses are all it needs
        xformers, xops, fmha = types.ModuleType("xformers"), types.ModuleType("xformers.ops"), types.ModuleType("xformers.ops.fmha")

        class BlockDiagonalMask:
            @staticmethod
            def from_seqlens(q_seqlen, kv_seqlen=None):
                return object()

        fmha.BlockDiagonalMask, xops.fmha, xformers.ops = BlockDiagonalMask, fmha, xops
        sys.modules.update({"xformers": xformers, "xformers.ops": xops, "xformers.ops.fmha": fmha})
    import xformers.ops as xops

    blocks = {}
    from_seqlens = xops.fmha.BlockDiagonalMask.from_seqlens

    def record(q_seqlen, kv_seqlen=None, *a, **k):
        mask = from_seqlens(q_seqlen, kv_seqlen, *a, **k)
        blocks[id(mask)] = (list(q_seqlen), list(kv_seqlen if kv_seqlen is not None else q_seqlen))
        return mask

    def sdpa(q, k, v):  # (B, L, H, C)
        return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)

    def attention(q, k, v, attn_bias=None, **_):
        if attn_bias is None:
            return sdpa(q, k, v)
        q_lens, kv_lens = blocks.pop(id(attn_bias))
        blocks.clear()
        if len(q_lens) == 1:
            return sdpa(q, k, v)
        out, qs, ks = torch.empty(*q.shape[:3], v.shape[-1], device=q.device, dtype=q.dtype), 0, 0
        for ql, kl in zip(q_lens, kv_lens):
            out[:, qs:qs + ql] = sdpa(q[:, qs:qs + ql], k[:, ks:ks + kl], v[:, ks:ks + kl])
            qs, ks = qs + ql, ks + kl
        return out

    xops.fmha.BlockDiagonalMask.from_seqlens = staticmethod(record)
    xops.memory_efficient_attention = attention


def _commit(reference: str) -> str:
    """The commit of the reference clone: from git, or from a ``COMMIT`` file in a copy without its .git folder."""
    path = os.path.join(reference, "COMMIT")
    if os.path.isfile(path):
        with open(path) as f:
            return f.read().strip()
    try:
        return subprocess.run(["git", "-C", reference, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:  # no git on this machine
        return ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", required=True, help="path to a clone of microsoft/TRELLIS")
    parser.add_argument("--flexicubes", required=True, help="path to a clone of the FlexiCubes submodule")
    parser.add_argument("--out", default=os.path.expanduser("~/.cache/sculptors/parity/trellis_text"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="native", choices=["native", "float32"])
    parser.add_argument("--attention", default="pytorch", choices=["pytorch", "xformers"])
    parser.add_argument("--cases", type=int, default=len(PROMPTS))
    args = parser.parse_args()

    os.environ.update(ATTN_BACKEND="xformers", SPARSE_ATTN_BACKEND="xformers", SPCONV_ALGO="native")
    target = os.path.join(args.reference, "trellis", "representations", "mesh", "flexicubes")
    if not os.path.isfile(os.path.join(target, "flexicubes.py")):  # the submodule of a plain clone is empty
        os.makedirs(target, exist_ok=True)
        for name in ("flexicubes.py", "tables.py"):
            shutil.copy(os.path.join(args.flexicubes, name), os.path.join(target, name))
    _stub_missing(["open3d", "kaolin", "rembg", "utils3d", "nvdiffrast", "diff_gaussian_rasterization", "diffoctreerast", "pyvista",
                   "pymeshfix", "igraph", "xatlas", "imageio", "plyfile", "flash_attn", "cv2", "trimesh", "vox2seq", "PIL"])
    sys.path.insert(0, args.reference)
    if args.attention == "pytorch":  # before the original is imported: it binds xformers at import
        _attention_through_pytorch()
    from huggingface_hub import hf_hub_download
    from trellis import models as trellis_models
    from trellis.modules import sparse as sp
    from trellis.pipelines import TrellisTextTo3DPipeline, samplers

    device = args.device
    with open(hf_hub_download(REPO, "pipeline.json")) as f:
        config = json.load(f)["args"]
    loaded = {}
    for key in MODELS:  # not the Gaussian and radiance-field decoders
        try:
            loaded[key] = trellis_models.from_pretrained(f"{REPO}/{config['models'][key]}")
        except Exception:  # noqa: BLE001 - a file of another repo, as in the original loader
            loaded[key] = trellis_models.from_pretrained(config["models"][key])
        loaded[key].eval().to(device)
        if args.dtype == "float32":
            loaded[key].convert_to_fp32()
            loaded[key].dtype, loaded[key].use_fp16 = torch.float32, False
    pipe = TrellisTextTo3DPipeline(
        models=loaded,
        sparse_structure_sampler=getattr(samplers, config["sparse_structure_sampler"]["name"])(**config["sparse_structure_sampler"]["args"]),
        slat_sampler=getattr(samplers, config["slat_sampler"]["name"])(**config["slat_sampler"]["args"]),
        slat_normalization=config["slat_normalization"], text_cond_model=config["text_cond_model"])
    pipe.sparse_structure_sampler_params = config["sparse_structure_sampler"]["params"]
    pipe.slat_sampler_params = config["slat_sampler"]["params"]
    structure_flow, structure_decoder = loaded["sparse_structure_flow_model"], loaded["sparse_structure_decoder"]
    latent_flow, mesh_decoder = loaded["slat_flow_model"], loaded["slat_decoder_mesh"]
    std = torch.tensor(config["slat_normalization"]["std"])[None].to(device)
    mean = torch.tensor(config["slat_normalization"]["mean"])[None].to(device)

    os.makedirs(args.out, exist_ok=True)
    t = torch.tensor([TIMESTEP], device=device)
    report = []
    with torch.no_grad():
        for i, prompt in enumerate(PROMPTS[: args.cases]):
            seed = i + 1
            cond = pipe.get_cond([prompt])
            out = {"cond": cond["cond"], "neg_cond": cond["neg_cond"]}

            # -- structure stage, with the noise pipeline.run draws
            torch.manual_seed(seed)
            r = structure_flow.resolution
            noise = torch.randn(1, structure_flow.in_channels, r, r, r)
            out["structure_noise"] = noise
            out["structure_flow_out"] = structure_flow(noise.to(device), t, cond["cond"])
            ret = pipe.sparse_structure_sampler.sample(structure_flow, noise.to(device), **cond, **pipe.sparse_structure_sampler_params,
                                                      verbose=False)
            out["structure_early"], out["structure_latent"] = ret.pred_x_t[EARLY_STEPS - 1], ret.samples
            logits = structure_decoder(ret.samples)
            out["structure_logits"] = logits
            coords = torch.argwhere(logits > 0)[:, [0, 2, 3, 4]].int()
            out["coords"] = coords

            # -- latent stage
            latent_noise = torch.randn(coords.shape[0], latent_flow.in_channels)
            out["latent_noise"] = latent_noise
            x = sp.SparseTensor(feats=latent_noise.to(device), coords=coords)
            out["latent_flow_out"] = latent_flow(x, t, cond["cond"]).feats
            ret = pipe.slat_sampler.sample(latent_flow, x, **cond, **pipe.slat_sampler_params, verbose=False)
            assert torch.equal(ret.samples.coords, coords)
            out["latent_early"] = ret.pred_x_t[EARLY_STEPS - 1].feats
            slat = ret.samples * std + mean
            out["latent"] = slat.feats

            # -- mesh decoder and extraction
            grabbed = {}
            hook = mesh_decoder.out_layer.register_forward_hook(lambda m, inp, o: grabbed.update(coords=o.coords, feats=o.feats))
            mesh = mesh_decoder(slat)[0]
            hook.remove()
            out["decoded_coords"], out["decoded_feats"] = grabbed["coords"], grabbed["feats"]
            out["vertices"], out["faces"], out["vertex_attrs"] = mesh.vertices, mesh.faces, mesh.vertex_attrs

            # -- the same through the original's own entry point
            run = pipe.run(prompt, seed=seed, formats=["mesh"])["mesh"][0]
            same = run.faces.shape == mesh.faces.shape and bool(torch.equal(run.faces, mesh.faces))
            drift = float((run.vertices - mesh.vertices).abs().max()) if same else float("nan")
            report.append({"prompt": prompt, "seed": seed, "voxels": int(coords.shape[0]), "decoded_voxels": int(grabbed["coords"].shape[0]),
                           "vertices": int(mesh.vertices.shape[0]), "faces": int(mesh.faces.shape[0]), "run_equals_staged": same,
                           "run_vertex_drift": drift, "run_vertices": int(run.vertices.shape[0]), "run_faces": int(run.faces.shape[0])})
            print(report[-1], flush=True)
            save_file({k: v.detach().cpu().contiguous() for k, v in out.items()}, os.path.join(args.out, f"case_{i}.safetensors"))

    meta = {
        "repo": REPO, "prompts": PROMPTS[: args.cases], "device": device, "dtype": args.dtype, "attention": args.attention,
        "early_steps": EARLY_STEPS, "timestep": TIMESTEP, "sampler": config["sparse_structure_sampler"]["params"],
        "torch": torch.__version__, "cases": report,
        "reference_commit": _commit(args.reference),
    }
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"wrote {args.cases} cases to {args.out}")


if __name__ == "__main__":
    main()
