# Installation

sculptors needs Python 3.10 or later and PyTorch 2.4 or later. It is not on PyPI yet; install it from a clone of the repository.

```bash
git clone <the repository URL>
cd sculptors
pip install -e ".[transformers]"
```

The `transformers` extra is needed by every image-to-3D pipeline, because their image encoders (DINOv2, DINOv3) are 🤗 Transformers models. Check the install with:

```bash
sculptors env
```

which prints the versions of the library, Python and PyTorch, the accelerator found, and which optional packages are present.

## Dependencies

The base install has seven dependencies: `torch`, `numpy`, `scipy`, `pillow`, `huggingface_hub`, `safetensors` and `pyfqmr`.

None of the supported models needs a compiled extension of its original repository. The sparse convolutions, the attention, the surface extraction, the rasteriser and the texture baking are written in PyTorch, NumPy and SciPy. The one compiled dependency is `pyfqmr`, which simplifies meshes; it ships wheels for Linux, macOS and Windows, so installing it compiles nothing on those platforms.

## Optional extras

| Extra | Installs | Needed for |
|---|---|---|
| `transformers` | `transformers>=4.56` | Every image-to-3D pipeline, and the text encoder of TRELLIS. The lower bound is the release that added DINOv3, which TRELLIS.2 and Pixal3D use |
| `mesh` | `xatlas`, `trimesh`, `scikit-image` | UV unwrapping with fewer seams below 50,000 faces; mesh file formats beyond OBJ, PLY, STL and GLB; Marching Cubes as an alternative surface extraction |
| `fast` | `meshoptimizer`, `xatlas` | A guaranteed face budget in [`MeshProcessor.postprocess`] (`hard_budget=True`). meshoptimizer is published as source only, so installing it compiles C++ |
| `dev` | `pytest`, `xatlas`, `trimesh` | Running the tests |

```bash
pip install -e ".[transformers,mesh]"
```

## Gated weights

TRELLIS.2 and Pixal3D use DINOv3 as their image encoder. Its repository, `facebook/dinov3-vitl16-pretrain-lvd1689m`, is gated: open its page on the Hub, accept the licence with your account, then log in before the first load.

```bash
hf auth login
```

TripoSG and BiRefNet are not gated.

## Disk space

The original weights are downloaded into the 🤗 Hub cache and converted into `~/.cache/sculptors`. Set the `SCULPTORS_CACHE` environment variable to put the converted folders elsewhere.

| Model | Download |
|---|---|
| TripoSG | 8 GB |
| TRELLIS.2 | 15 GB, plus DINOv3 |
| Pixal3D | 24 GB, plus DINOv3 and the NAF upsampler |
| TRELLIS (text) | 4.5 GB, plus the CLIP text encoder (1.7 GB downloaded, 0.5 GB kept) |
| BiRefNet | 0.4 GB |

Conversion rewrites the configs and links the weight files into the converted folder. When the two caches are on the same filesystem the weights are hard-linked and take no extra space; across filesystems they are copied.

## Run the tests

```bash
pip install -e ".[dev]"
pytest
```

The default run needs no weights. The parity tests, which compare each model with fixtures made by its original repository, are selected with `pytest -m parity`; see [How models are verified](conceptual/parity).
