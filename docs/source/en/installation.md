# Installation

sculptors needs Python 3.10 or later and PyTorch 2.4 or later. It is not on PyPI yet; install it from a clone of the repository.

```bash
pip install -e .                    # torch, numpy, scipy, pillow, huggingface_hub, safetensors, pyfqmr
pip install -e ".[transformers]"    # the image encoders: DINOv2 (TripoSG), DINOv3 (TRELLIS.2, Pixal3D)
pip install -e ".[mesh]"            # xatlas, trimesh, scikit-image
pip install -e ".[fast]"            # meshoptimizer: a hard face budget for retopology
sculptors env                       # versions, accelerator, optional packages found
```

| Extra | Needed for |
|---|---|
| `transformers` | Every image-to-3D pipeline. `transformers>=4.56` is required: DINOv3 was added in that release |
| `mesh` | Fewer UV seams below 50,000 faces (xatlas), more mesh file formats (trimesh), Marching Cubes (scikit-image) |
| `fast` | `hard_budget=True` in [`ClassicalRetopologyPipeline`]. meshoptimizer is published as source only, so installing it compiles C++ |

None of the models needs a compiled extension of its original repository. The one compiled dependency of the base install is `pyfqmr`, which simplifies meshes and ships wheels for Linux, macOS and Windows.

## Gated weights

TRELLIS.2 and Pixal3D use DINOv3 as their image encoder. Its repository, `facebook/dinov3-vitl16-pretrain-lvd1689m`, is gated: accept its licence on the Hub with your account, then log in with `hf auth login` before the first load.

## Devices

| Device | State |
|---|---|
| CUDA | All pipelines. The measurements in this documentation were taken on an RTX PRO 6000 with PyTorch 2.7 |
| Apple GPU (MPS) | TripoSG runs end to end, slowly. Of TRELLIS.2 only the structure stage was checked there |
| CPU | Classical retopology and the mesh utilities. The generators run but are impractically slow |
