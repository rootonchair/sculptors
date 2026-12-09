# Installation

sculptors needs Python 3.10 or later and PyTorch 2.4 or later. It is not on PyPI yet; install it from a clone of the repository.

```bash
git clone https://github.com/rootonchair/sculptors.git
cd sculptors
pip install -e .
```

Check the install with:

```bash
sculptors env
```

which prints the versions of the library, Python and PyTorch, the accelerator found, and which optional packages are present.

## Dependencies

The base install has ten dependencies: `torch`, `numpy`, `scipy`, `pillow`, `huggingface_hub`, `safetensors`, `tqdm`, `pyfqmr`, `transformers` and `opencv-python`. `transformers` provides the image and text encoders of every generation pipeline (DINOv2, DINOv3, CLIP); its lower bound, 4.56, is the release that added DINOv3. OpenCV does the resizes of Hunyuan3D's preprocessing, as the original does.

None of the supported models needs a compiled extension of its original repository. The sparse convolutions, the attention, the surface extraction, the rasteriser and the texture baking are written in PyTorch, NumPy and SciPy. The compiled dependencies, `pyfqmr` (mesh simplification) and OpenCV, ship wheels for Linux, macOS and Windows, so installing them compiles nothing on those platforms.

## Optional extras

| Extra | Installs | Needed for |
|---|---|---|
| `mesh` | `xatlas`, `trimesh` | UV unwrapping with fewer seams below 50,000 faces; mesh file formats beyond OBJ, PLY, STL and GLB |
| `dev` | the `mesh` extra, `pytest`, `scikit-image` | Running the tests |

```bash
pip install -e ".[mesh]"
```

## Used when installed

These packages are not installed by any extra. The library uses them when they are present; `sculptors env` says which are.

| Package | Install | What it adds |
|---|---|---|
| `meshoptimizer` | `pip install meshoptimizer` | Becomes the default simplifier: a guaranteed face budget in `sculptors.geom.decimate` (`hard_budget=True`), and UVs and vertex attributes kept through simplification. It is published as source only, so installing it compiles C++ |
| `scikit-image` | `pip install scikit-image` | Marching Cubes as an alternative surface extraction (`method="marching_cubes"`); no pipeline uses it by default |
| `fast-simplification` | `pip install fast-simplification` | A fallback simplifier, used only when `pyfqmr` is missing |
| `pyfqmr-triflow` | see [TriFlow](api/pipelines/triflow) | A faster constrained edge collapse for TriFlow, with the same result |

## Gated weights

TRELLIS.2 and Pixal3D use DINOv3 ViT-L/16 as their image encoder, and IDOL uses DINOv3 ViT-H+/16. Their repositories, `facebook/dinov3-vitl16-pretrain-lvd1689m` and `facebook/dinov3-vith16plus-pretrain-lvd1689m`, are gated: open its page on the Hub, accept the licence with your account, then log in before the first load.

```bash
hf auth login
```

The other models and BiRefNet are not gated.

## Disk space

The converted weights are downloaded into the 🤗 Hub cache. Converting the originals yourself needs the same space again when the files cannot be linked.

| Model | Download |
|---|---|
| TripoSG | 8 GB |
| TRELLIS.2 | 15 GB, plus DINOv3 |
| Pixal3D | 24 GB, plus DINOv3 and the NAF upsampler |
| TRELLIS (text) | 5 GB, the CLIP text encoder included |
| Hunyuan3D 2.1 (shape) | 7 GB |
| Hunyuan3D 2.0 / 2mv (each variant) | 5 GB |
| Hunyuan3D 2mini (each variant) | 4 GB |
| IDOL | 2.6 GB, plus DINOv3 ViT-H+/16 (3.2 GB) and BiRefNet |
| TriFlow | 1.2 GB |
| BiRefNet | 0.4 GB |

Conversion rewrites the configs and links the weight files into the converted folder. When the two caches are on the same filesystem the weights are hard-linked and take no extra space; across filesystems they are copied.

## Run the tests

```bash
pip install -e ".[dev]"
pytest
```

The default run needs no weights. The parity tests, which compare each model with fixtures made by its original repository, are selected with `pytest -m parity`; see [How models are verified](conceptual/parity).
