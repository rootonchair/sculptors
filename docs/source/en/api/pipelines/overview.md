# Pipelines

Pipelines run a whole task in one call. A pipeline bundles the components the task needs, which may be several independently trained models, a scheduler and a processor, and loads them from one folder.

All pipelines are built from the base [`Pipeline`] class, which provides loading, saving and device handling. A pipeline loaded with [`~Pipeline.from_pretrained`] is detected from the repository's index, and its components are passed to the `__init__` of the pipeline class.

Each pipeline also belongs to a task through one of the task classes below. A task fixes the inputs, the result and the names of the shared arguments; see [Tasks and the call contract](../../conceptual/tasks).

> [!WARNING]
> Pipelines are for inference. `__call__` is decorated with `torch.no_grad`, and the pipelines offer nothing for training.

| Pipeline | Task | Stages | `output_type` | A list of images |
|---|---|---|---|---|
| [`TripoSGPipeline`](triposg) | `image-to-3d` | `shape` | `"mesh"`, `"sdf"`, `"latent"` | one batch |
| [`Trellis2Pipeline`](trellis2) | `image-to-3d` | `structure`, `shape`, `shape_hr`, `texture` | `"mesh"`, `"raw"`, `"latent"` | one after another |
| [`Pixal3DPipeline`](pixal3d) | `image-to-3d` | `structure`, `shape`, `shape_hr`, `texture` | `"mesh"`, `"raw"`, `"latent"` | one after another |
| [`ClassicalRetopologyPipeline`](classical_retopology) | `mesh-to-mesh` | none | `"mesh"` | |
| [`ImageToCleanAssetPipeline`](image_to_clean_asset) | `image-to-3d` | those of its components | `"mesh"` | as its base pipeline |

For task-oriented guides, start with the [Quickstart](../../quicktour) or [Image-to-3D](../../using/image_to_3d).

## Pipeline

[[autodoc]] Pipeline
    - all
    - from_pretrained
    - save_pretrained
    - to
    - enable_model_cpu_offload
    - components
    - device
    - dtype
    - register_components
    - on_device
    - provenance

## Task classes

There is one class per task, and its `__call__` defines the call of the task: the inputs, the shared arguments with their defaults, and the output. A pipeline subclasses the class of its task and overrides `__call__` with its own, which starts with the same signature.

### ImageTo3DPipeline

[[autodoc]] ImageTo3DPipeline
    - __call__

### TextTo3DPipeline

[[autodoc]] TextTo3DPipeline
    - __call__

### MeshToMeshPipeline

[[autodoc]] MeshToMeshPipeline
    - __call__

### MeshTexturingPipeline

[[autodoc]] MeshTexturingPipeline
    - __call__

## pipeline

[[autodoc]] pipeline

## TaskPipeline

[[autodoc]] pipelines.task.TaskPipeline
    - __call__
