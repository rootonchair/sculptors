# sculptors

sculptors is a Python library for open 3D generation models, built in the style of 🤗 Diffusers. Every model is loaded with `Pipeline.from_pretrained`, called like a function, and returns meshes (or 3D Gaussians) that you can export to GLB, OBJ or PLY. The models are ports of the original implementations that load the authors' weights unchanged, and none of them needs the compiled CUDA extensions of its original repository: sparse convolution, attention, surface extraction, texture baking and mesh processing are written in PyTorch, NumPy and SciPy. The one compiled dependency is `pyfqmr` for mesh simplification, which ships prebuilt wheels.

Documentation: [`docs/source/en`](docs/source/en/index.md), starting with the [quickstart](docs/source/en/quicktour.md).

## Installation

sculptors needs Python 3.10 or later and PyTorch 2.4 or later. It is not on PyPI yet; install it from GitHub:

```bash
pip install "sculptors @ git+https://github.com/rootonchair/sculptors.git"
```

or from a clone, for development:

```bash
git clone https://github.com/rootonchair/sculptors.git
cd sculptors
pip install -e .
sculptors env   # prints versions, the accelerator found and the optional packages present
```

| Extra | Installs | Needed for |
| --- | --- | --- |
| `mesh` | `xatlas`, `trimesh` | UV unwrapping with fewer seams below 50,000 faces, mesh formats beyond OBJ, PLY, STL and GLB |
| `dev` | the `mesh` extra, `pytest`, `scikit-image` | Running the tests |

The base install includes 🤗 Transformers (the image and text encoders of the pipelines) and OpenCV. A few more packages, such as `meshoptimizer` for exact face budgets, are used when installed; see [Installation](docs/source/en/installation.md#used-when-installed).

TRELLIS.2, Pixal3D and IDOL use DINOv3, whose Hub repository is gated: accept its licence on the Hub and run `hf auth login` before the first load. See [Installation](docs/source/en/installation.md) for details and download sizes.

## Quickstart

Generate a mesh from an image and export it:

```python
import PIL.Image
import torch
import sculptors as sc

pipe = sc.Pipeline.from_pretrained("sculptors-community/TripoSG").to("cuda")

image = PIL.Image.open("object.png")  # an RGBA cut-out: its alpha channel is the object mask
mesh = pipe(image=image, generator=torch.Generator("cpu").manual_seed(0)).meshes[0]
sc.export_to_glb(mesh, "object.glb")
```

For a photo without an alpha channel, give the pipeline a background remover first:

```python
pipe.background_remover = sc.BiRefNet.from_pretrained("ZhengPeng7/BiRefNet", dtype=torch.float16).to("cuda")
mesh = pipe(image=PIL.Image.open("photo.jpg")).meshes[0]
```

Or build a pipeline by task in one line; it takes file paths directly:

```python
mesh = sc.pipeline("image-to-3d", "sculptors-community/TripoSG", device="cuda")("cutout.png")
```

Every image-to-3D pipeline is called the same way and returns `.meshes`. Scripts in [`examples/`](examples) go from an image or a prompt to a GLB file.

## Supported models

| Model | Task | Licence of the weights | Weights |
| --- | --- | --- | --- |
| [TripoSG](docs/source/en/api/pipelines/triposg.md) | image → mesh | MIT | [`sculptors-community/TripoSG`](https://huggingface.co/sculptors-community/TripoSG) |
| [TRELLIS.2](docs/source/en/api/pipelines/trellis2.md) | image → mesh with PBR textures | MIT; the DINOv3 encoder is gated under its own licence | [`sculptors-community/TRELLIS.2-4B`](https://huggingface.co/sculptors-community/TRELLIS.2-4B) |
| [Pixal3D](docs/source/en/api/pipelines/pixal3d.md) | image → mesh with PBR textures, aligned with the image | MIT; DINOv3 as above; the NAF upsampler is Apache-2.0 | [`sculptors-community/Pixal3D`](https://huggingface.co/sculptors-community/Pixal3D) |
| [TRELLIS](docs/source/en/api/pipelines/trellis.md) | text → mesh with a base-colour texture | MIT; the FlexiCubes extraction is Apache-2.0 | [`sculptors-community/TRELLIS-text-xlarge`](https://huggingface.co/sculptors-community/TRELLIS-text-xlarge) |
| [IDOL](docs/source/en/api/pipelines/idol.md) | image → 3D Gaussians (`image-to-3dgs`) | Apache-2.0; DINOv3 as above; the FLUX.2 VAE (from FLUX.2-klein) is Apache-2.0 | [`sculptors-community/IDOL`](https://huggingface.co/sculptors-community/IDOL) |
| [Hunyuan3D 2.1](docs/source/en/api/pipelines/hunyuan3d.md) (shape) | image → mesh | Tencent Hunyuan 3D 2.1 community licence; does not apply in the EU, the UK and South Korea | Convert with `scripts/convert_hunyuan3d_to_sculptors.py` |
| [Hunyuan3D 2.0, 2mini, 2mv](docs/source/en/api/pipelines/hunyuan3d.md) (shape; fast and turbo variants) | image (2mv: several views) → mesh | Tencent Hunyuan 3D 2.0 community licence; does not apply in the EU, the UK and South Korea | Convert with `scripts/convert_hunyuan3d2_to_sculptors.py` |
| [TriFlow](docs/source/en/api/pipelines/triflow.md) | mesh → mesh with artist-like triangle topology | ADPNCL v1.0, non-commercial | Convert with `scripts/convert_triflow_to_sculptors.py` |
| [BiRefNet](docs/source/en/api/models/birefnet.md) | image → foreground mask (the optional `background_remover` component) | MIT | [`ZhengPeng7/BiRefNet`](https://huggingface.co/ZhengPeng7/BiRefNet), loaded as published |

The converted repositories in [`sculptors-community`](https://huggingface.co/sculptors-community) hold the original authors' weight files, arranged as sculptors pipeline folders. For the models whose licence is non-commercial or regional, the converted repositories are not public: convert the original weights yourself with the script named in the table, then load the folder.

```bash
python scripts/convert_triflow_to_sculptors.py --output ./TriFlow
```

```python
pipe = sc.Pipeline.from_pretrained("./TriFlow")
```

Check the licence of the weights, and of every component a pipeline loads, before you use them. Each port is checked stage by stage against its original implementation; see [How models are verified](docs/source/en/conceptual/parity.md) and the results on each model's page.

## Documentation

- **Tasks and outputs.** Each pipeline belongs to a task (`image-to-3d`, `image-to-3dgs`, `text-to-3d`, `mesh-to-mesh`, `mesh-texturing`) that fixes its inputs, its arguments and its result. See [Tasks and the call contract](docs/source/en/conceptual/tasks.md), [Image-to-3D](docs/source/en/using/image_to_3d.md) and [Controlling generation](docs/source/en/using/controlling_generation.md).
- **Mesh processing and export.** Simplify, repair, unwrap and export any mesh, or re-export a generation with other settings: [Working with meshes](docs/source/en/using/mesh_processing.md) and [Outputs and export](docs/source/en/using/outputs_and_export.md).
- **Loading, schedulers and components.** How a pipeline folder is laid out, how to swap a component or a scheduler, and the API of each one: [Loading pipelines](docs/source/en/using/loading.md), [Schedulers](docs/source/en/api/schedulers.md), [Processors](docs/source/en/api/processors.md) and the [models overview](docs/source/en/api/models/overview.md).
- **Memory and speed.** Model offloading, precision and measured costs: [Reduce memory usage](docs/source/en/optimization/memory.md) and [Speed and precision](docs/source/en/optimization/speed.md).
- **Command line and server.** `sculptors env` and `sculptors serve`: [Command line and server](docs/source/en/using/cli_and_server.md).
- **Adding a model.** The pieces of a port and where they go: [How to add a model](docs/source/en/conceptual/contribution.md).

## Running the tests

```bash
pip install -e ".[dev]"
pytest
```

The default run needs no weights. The parity tests compare each port with fixtures made by running its original repository (`tests/parity/make_*_fixtures.py`); they are selected with `pytest -m parity` and skipped when the fixtures or weights are absent. See [How models are verified](docs/source/en/conceptual/parity.md#run-the-parity-tests).

## Licence

The sculptors code is released under the [Apache License 2.0](LICENSE). Model weights are not part of this repository and carry their own licences, listed in the table above.
