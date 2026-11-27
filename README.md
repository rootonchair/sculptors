# sculptors

One diffusers-style API for open 3D generation models, from `from_pretrained` to an exported mesh.
Installs on a stock PyTorch with nothing compiled: every sparse and mesh op has a pure PyTorch / NumPy / SciPy implementation.

This is version 0.1: the library foundation from the spec (`Spec open-source 3D generation pipeline library-2.md`).
The spec's working name was Forma; the code uses the name it chose, `sculptors`.

## Status

| Area | In 0.1 | Not yet |
| --- | --- | --- |
| Core types | `Mesh`, `Material`, `Asset`, `SDFGrid`, `SparseTensor` | |
| Sparse backend | Reference backend: submanifold and strided conv, down/up-sampling, reference-guided subdivide, full / windowed / serialized self-attention, cross-attention; backend registry and `set_backend` | Accelerated backends (spconv, FlexGEMM, fVDB, flash-attention) |
| Geometry | Surface nets on dense and sparse SDFs, Marching Cubes via scikit-image, mesh → SDF with flood-fill watertighting, QEM decimation, hole filling, UV unwrap, lathe rebuild, LOD chain | Dual contouring with normals, quad remeshers |
| Raster | Tile-based rasterizer, UV-space texture baking with seam dilation | Camera rendering, projection of a reference image |
| Loading | `Pipeline.from_pretrained` with `sculptors_index.json`, per-pipeline component loading, shared components, components from `transformers` / `diffusers` (`[library, class]` index entries), `ModelMixin` with `subfolder` / `dtype` / `variant`, `enable_model_cpu_offload`, converter registry | Converters for original checkpoints, LoRA |
| Pipelines | `ClassicalRetopologyPipeline` (no weights), the SparseFlow reference family, `ImageToCleanAssetPipeline`, `sculptors.pipeline(task)` | **Ports of TRELLIS.2, Pixal3D, TriFlow, Direct3D-S2, Hunyuan3D 2.1** |
| Around it | Processors, flow-matching Euler and Heun samplers, `sculptors.eval` metrics, `sculptors serve`, 65 tests | Training examples, benchmark splits, render-based FID, quad-pairable ratio, ComfyUI pack |

**No ported model ships yet.** A model counts as supported only with a parity test against its reference repo, which needs that repo's weights and a CUDA machine. The SparseFlow family is a small two-stage sparse flow architecture written on the same building blocks; it has no trained weights and exists to exercise and document the pipeline contract.

## Install

```bash
pip install -e .            # torch, numpy, scipy, pillow, huggingface_hub, safetensors
pip install -e ".[mesh]"    # + xatlas, trimesh, scikit-image
pip install -e ".[fast]"    # + meshoptimizer (see the note below)
sculptors env               # versions, accelerator, optional packages found
```

Without the extras, UV unwrapping falls back to a per-triangle atlas and decimation to a NumPy QEM.

## Retopology on any mesh

```python
import sculptors as sc

mesh  = sc.load_mesh("scan.stl")
retopo = sc.ClassicalRetopologyPipeline()
out   = retopo(mesh=mesh, face_count=6000)      # original scale and position kept
print(out.face_counts, out.reports[0])           # achieved count, topology report
sc.export_to_glb(out.meshes[0], "scan_retopo.glb")
```

`face_count` is a target; `hard_budget=True` guarantees it. Meshes that are not watertight are remeshed through a flood-filled SDF first, with a warning.

## Pipelines

```python
import torch, sculptors as sc

pipe  = sc.Pipeline.from_pretrained("path/or/repo", dtype=torch.bfloat16).to("cuda")   # class read from sculptors_index.json
image = sc.load_image("chair.png")
asset = pipe(image=image, generator=torch.Generator("cpu").manual_seed(0)).assets[0]
sc.export_to_glb(asset, "chair.glb")

# Stage by stage; each pipeline loads only its own components.
shape_pipe = sc.SparseFlowShapePipeline.from_pretrained(repo)
tex_pipe   = sc.SparseFlowTexturePipeline.from_pretrained(repo, image_encoder=shape_pipe.image_encoder)
shape = shape_pipe(image=image, generator=g).meshes[0]
clean = retopo(mesh=shape, face_count=4000).meshes[0]
asset = tex_pipe(mesh=clean, image=image, generator=g).assets[0]

# The same flow, ready-made.
pipe = sc.ImageToCleanAssetPipeline.from_pretrained(repo, retopology=retopo)
pipe.enable_model_cpu_offload()
asset = pipe(image=image, face_count=4000, generator=g).assets[0]
```

To try this without weights, `examples/sparseflow_random_weights.py` builds a tiny random SparseFlow repo and runs all three flows.

Models with weights are pipeline components, as in diffusers: the image encoder (`image_encoder`, e.g. a DINO model loaded from `transformers`) and the optional background remover (`background_remover`, anything with `predict_masks`). The processor holds no weights. The remover runs only on images without an alpha channel.

Every generator pipeline takes `num_inference_steps`, `guidance_scale`, `generator`, `output_type`, `return_dict` and `callback_on_step_end`. There is no `seed` argument.

## Processors, one-liner, server

```python
proc   = sc.AutoProcessor.from_pretrained(repo)
inputs = proc(images=image, return_tensors="pt")             # crop to the mask, resize, normalize; masks= takes your own

inputs = sc.MeshProcessor(resolution=256)(meshes=mesh)       # watertight, unit cube, sparse SDF band
inputs.sdf, inputs.transform                                  # SparseTensor; transform.undo(mesh) maps results back

retopo = sc.pipeline("mesh-retopology")
clean  = retopo("scan.obj", face_count=6000)
```

```bash
sculptors serve path/or/repo --port 8000        # or: sculptors serve classical-retopology
```

`POST /v1/generate` takes `{"inputs": {"image" | "mesh": <base64>}, "parameters": {...}, "seed": 0, "output_format": "glb"}` for every pipeline; `GET /v1/pipeline` lists what the loaded pipeline accepts. Files travel inline; the server does not read paths or fetch URLs from requests.

## Sparse backend

```python
from sculptors.sparse import SparseTensor, SparseConv3d

x = SparseTensor(coords, feats, resolution=256)     # coords int32 (N, 4) = [batch, x, y, z]
y = SparseConv3d(64, 64)(x)                          # neighbour maps cached on the coords
sc.set_backend("reference")                          # force the pure-PyTorch ops
```

Sparse conv and attention are tested against dense `Conv3d` and SDPA to 1e-5. `examples/benchmark_sparse.py` times the ops; on an Apple M-series laptop with 200k voxels and 64 channels a cached submanifold conv takes about 420 ms on CPU and 200 ms on MPS. The spec's latency target is defined against each model's CUDA stack and has not been measured.

## Adding a model

Model classes with a config (`ModelMixin`), a converter registered with `sculptors.convert.register_converter`, a pipeline folder under `sculptors/pipelines/`, a processor, a parity test on 5 fixed inputs with stored initial noise, and a model card.

## Tests

```bash
pip install -e ".[dev]" && pytest
```

## Notes on the spec

- `meshoptimizer` is published on PyPI as a source distribution only, so installing it compiles C++ locally. It is therefore an optional extra here, not a default dependency as the spec assumed.
- The index file is `sculptors_index.json` (the spec's `forma_index.json`).
- `load_image` converts to RGB as specified, which drops alpha. To use an existing alpha channel as the foreground mask, pass the RGBA PIL image directly.
- No license file yet: that waits on the spec's open question about who owns the project.
