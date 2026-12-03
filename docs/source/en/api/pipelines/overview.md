# Pipelines

A pipeline runs a whole task in one call: it holds the models, the sampler and the processor a task needs, loads them from one folder, and returns finished results.

As in 🤗 Diffusers, every pipeline writes its own `__call__`, and no call logic is shared through a base class. What keeps pipelines alike is the task each belongs to: a task fixes the inputs, the result and the names of the arguments, and `tests/test_pipeline_contract.py` checks every pipeline class against its task.

## Tasks

| Task | Class | Call | Result |
|---|---|---|---|
| `image-to-3d` | [`ImageTo3DPipeline`] | `pipe(image, *, output_type="mesh", face_count=None, return_dict=True, ...)` | `.meshes`: finished, export-ready meshes |
| `mesh-to-mesh` | [`MeshToMeshPipeline`] | `pipe(mesh, *, face_count=None, return_dict=True, ...)` | `.meshes` at the input's scale and position; `.reports` |
| `mesh-texturing` | [`MeshTexturingPipeline`] | `pipe(mesh, image, *, output_type="mesh", texture_size=..., return_dict=True, ...)` | `.meshes`: the same geometry with a material |

The task's inputs come first and can be passed by position. Every other argument is keyword-only.

No supported model implements `mesh-texturing` yet; the task is defined and exercised by a dummy pipeline in `sculptors.testing`. A `text-to-3d` task is specified but not built.

## Available pipelines

| Pipeline | Task | Stages | Extra `output_type` | Images per call |
|---|---|---|---|---|
| [`TripoSGPipeline`](triposg) | `image-to-3d` | `shape` | `"sdf"`, `"latent"` | a batch |
| [`Trellis2Pipeline`](trellis2) | `image-to-3d` | `structure`, `shape`, `shape_hr`, `texture` | `"raw"`, `"latent"` | one after another |
| [`Pixal3DPipeline`](pixal3d) | `image-to-3d` | the same four | `"raw"`, `"latent"` | one after another |
| [`ClassicalRetopologyPipeline`](classical_retopology) | `mesh-to-mesh` | none | none | one after another |
| [`ImageToCleanAssetPipeline`](image_to_clean_asset) | `image-to-3d` | those of its components | none | as its base pipeline |

## The result

[`Mesh`] is the only result type. A textured result is a mesh with a `material`.

- **Export-ready:** `pipe(...).meshes[0]` can be passed to [`export_to_glb`] as it is, for every pipeline.
- **Frame of a finished mesh:** inside the cube [-1, 1]^3, y up. TRELLIS.2 and Pixal3D results are converted to it; TripoSG already works in that cube. The direction the object faces is each model's own and is not unified yet.
- **On the CPU:** results are returned on the CPU whatever device the pipeline runs on.
- **`return_dict=False`** returns the output's fields as a tuple, `meshes` first.

## Argument groups

Only the task's own arguments are common to all its pipelines. The rest come in groups. A pipeline has a group whole or not at all, under the same names everywhere.

| Group | Arguments | Pipelines |
|---|---|---|
| Task core | `image`, `output_type`, `face_count`, `return_dict` | every image-to-3D pipeline |
| Denoising loop | `num_inference_steps`, `guidance_scale`, `generator`, `latents`, `callback_on_step_end` | TripoSG, TRELLIS.2, Pixal3D |
| Texture | `texture`, `texture_size` | TRELLIS.2, Pixal3D |
| Model-specific | `num_tokens`, `resolution`, `bounds` (TripoSG); `pipeline_type`, `max_num_tokens` (TRELLIS.2); `fov`, `mesh_scale` (Pixal3D) | |

An argument a pipeline has no use for is absent from its signature; it is not accepted and ignored. A feed-forward model, for example, would have the task core only.

### Denoising loop

- **`num_inference_steps`, `guidance_scale`:** one value, or a dict naming stages from `pipe.stages`. A stage that is not named keeps the model's released default.
- **`generator`:** a `torch.Generator`, or a list with one per image. It is the only source of randomness.
- **`latents`:** starting noise in place of the generator. A multi-stage pipeline takes a dict naming stages.
- **`callback_on_step_end`:** `fn(pipe, stage, step, timestep, {"latents": ...})`, called after every step of every sampling; `step` restarts at 0 for each stage. It may return `{"latents": ...}` to replace them.

### `output_type`

`output_type` selects how far the pipeline goes; it never changes the name of a field. A field that was not asked for is `None`.

| Value | Stops after | Field |
|---|---|---|
| `"mesh"` (default) | everything: the finished mesh | `meshes` |
| `"latent"` | the samplings; nothing is decoded | `latents` |
| `"sdf"` (TripoSG) | decoding to a signed distance grid | `sdfs` |
| `"raw"` (TRELLIS.2, Pixal3D) | the decoders, before the export step | `raw_meshes`, `voxel_coords`, `voxel_attrs`, `resolutions` |

`pipe.output_types` lists what a pipeline accepts.

## Loading and saving

A pipeline repository is one folder per component plus `sculptors_index.json`, which names the pipeline class and, for each component, the library and class that load it.

```python
pipe = sc.Pipeline.from_pretrained("microsoft/TRELLIS.2-4B", dtype="auto")    # the class is read from the index
pipe = sc.Trellis2Pipeline.from_pretrained(folder, background_remover=remover) # a component passed in is not loaded
pipe.save_pretrained("my-folder")
```

- **Original weights:** when the argument is the id of an original repository that has a converter, the weights are converted on first load into `~/.cache/sculptors` (or `SCULPTORS_CACHE`).
- **Components from other libraries:** an index entry may name a class of `transformers` or `diffusers`, and may name another repository to load it from, which is how a gated encoder is linked without being copied.
- **`dtype="auto"`** loads each model in the precision its weights were released for, when its config records one.

## Memory

- [`Pipeline.to`] moves every model to a device or dtype.
- [`Pipeline.enable_model_cpu_offload`] keeps the models on the CPU and moves each to the accelerator only while it runs. Use it for TRELLIS.2 and Pixal3D, whose models do not all fit at once on most GPUs.

## Pipeline

[[autodoc]] Pipeline
    - from_pretrained
    - save_pretrained
    - to
    - enable_model_cpu_offload
    - components
    - device
    - dtype

## ImageTo3DPipeline

[[autodoc]] ImageTo3DPipeline

## MeshToMeshPipeline

[[autodoc]] MeshToMeshPipeline

## MeshTexturingPipeline

[[autodoc]] MeshTexturingPipeline

## pipeline

[[autodoc]] pipeline
