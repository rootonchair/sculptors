# Tasks and the call contract

Every pipeline belongs to a task. A task fixes three things: what goes in, what comes out, and what the shared arguments are called. This page is the contract in full. It is what `tests/test_pipeline_contract.py` checks, and what a new pipeline has to satisfy.

## The tasks

| Task | Class | In | Out |
|---|---|---|---|
| `image-to-3d` | [`ImageTo3DPipeline`] | one or several images | one finished mesh per image |
| `image-to-3dgs` | [`ImageTo3DGSPipeline`] | one or several images | one set of 3D [`Gaussians`] per image |
| `text-to-3d` | [`TextTo3DPipeline`] | one or several prompts | one finished mesh per prompt |
| `mesh-to-mesh` | [`MeshToMeshPipeline`] | one or several meshes | one mesh per input, with other faces |
| `mesh-texturing` | [`MeshTexturingPipeline`] | meshes and reference images | the same meshes with a material |

`image-to-3d`, `image-to-3dgs` ([`IdolPipeline`]), `text-to-3d` ([`TrellisTextTo3DPipeline`]) and `mesh-to-mesh` ([`TriFlowPipeline`]) have supported models today. `mesh-texturing` has none yet and is exercised by a dummy pipeline in the test suite. Reducing a mesh without a learned model is not a task but post-processing: see `sculptors.geom.decimate` and [Working with meshes](../using/mesh_processing).

Each task class defines the call of its task in its `__call__`: the inputs, the shared arguments with their defaults, and the output. It holds no logic. A pipeline subclasses the class of its task and overrides `__call__` with its own, and the contract test compares the two signatures. `pipe.task` tells a tool what a pipeline does:

```py
pipe = sc.Pipeline.from_pretrained("sculptors-community/TripoSG")
pipe.task, pipe.output_types, pipe.stages
# ('image-to-3d', ('mesh', 'sdf', 'latent'), ('shape',))
```

## Signatures

The inputs of the task come first and may be passed by position. Everything else is keyword-only, so that an argument can be added to a pipeline without breaking its callers.

```py
# image-to-3d
pipe(image, *, output_type="mesh", face_count=None, return_dict=True, ...) -> ImageTo3DOutput

# image-to-3dgs
pipe(image, *, output_type="gaussians", num_gaussians=None, return_dict=True, ...) -> ImageTo3DGSOutput

# text-to-3d
pipe(prompt, *, output_type="mesh", face_count=None, return_dict=True, ...) -> TextTo3DOutput

# mesh-to-mesh
pipe(mesh, *, face_count=None, return_dict=True, ...) -> MeshOutput

# mesh-texturing
pipe(mesh, image, *, output_type="mesh", texture_size=..., return_dict=True, ...) -> MeshOutput
```

| Argument | Rule |
|---|---|
| `image` | A PIL image, an array, a tensor, or a list of them. A list returns one result per image, in order. A multi-view pipeline ([`Hunyuan3D2MVPipeline`]) takes the views of one object as a dict naming each view (`{"front": ..., "left": ...}`), or a list of such dicts |
| `mesh` | A [`Mesh`] or a list of them |
| `output_type` | Defaults to the task's result: `"mesh"`, or `"gaussians"` for `image-to-3dgs`. The accepted values are in `pipe.output_types`; any other raises |
| `num_gaussians` | `image-to-3dgs` only. Defaults to `None`, which means the model's own default |
| `face_count` | Defaults to `None`, which means the model's own default |
| `return_dict` | Defaults to `True`. `False` returns the output's fields as a tuple, the result (`meshes` or `gaussians`) first |

There is no `seed` argument on any pipeline.

## Argument groups

Beyond the task's own arguments, a pipeline has the arguments of the kind of model it wraps. They come in groups. A pipeline has a group whole or not at all, and the names never vary.

| Group | Arguments | Has it |
|---|---|---|
| Denoising loop | `num_inference_steps`, `generator`, `latents`, `callback_on_step_end`; `guidance_scale` when the model was trained for guidance | Flow and diffusion models |
| Texture | `texture`, `texture_size` | Image-to-3D models with a texture stage |

A pipeline with the denoising group also:

- names its samplings in a `stages` attribute;
- accepts `"latent"` as an `output_type`;
- takes one value or a dict naming stages for `num_inference_steps`, `guidance_scale` and `latents`;
- calls the callback as `fn(pipe, stage, step, timestep, {"latents": ...})`.

An argument a model has no use for is absent from its signature. A feed-forward reconstruction model has no steps to set, so it would have the task's arguments only; an autoregressive mesh model would have its own group (`max_new_tokens`, `temperature`), not this one. Code written against the task can rely on `pipe(image=...).meshes` for any model, and must not pass `num_inference_steps` without checking.

```py
import inspect

if "num_inference_steps" in inspect.signature(pipe.__call__).parameters:
    ...
```

## The result

- **One type.** Geometry is always a [`Mesh`]. A textured result is a mesh with a `material`.
- **One field.** Pipelines that produce geometry return it in `meshes`. `output_type` selects how far the pipeline goes and which field is filled; it never renames a field.
- **Finished.** A mesh in `meshes` can be passed to [`export_to_glb`] as it is.
- **A common frame for generated meshes.** Inside `[-1, 1]^3`, y up, on the CPU.
- **The input's frame for processed meshes.** A mesh-to-mesh or texturing pipeline keeps the scale and the position of its input.

> [!WARNING]
> The scale and the up axis of finished meshes are unified. The direction the object faces is not: it is still each model's own, pending a check of each against its original export.

## How the contract is enforced

🤗 Diffusers keeps its pipelines alike by convention and by a shared test class, not by inheritance. sculptors does the same.

- Each pipeline writes an explicit `__call__`, so its signature is visible to editors, to `inspect` and to the server.
- `tests/test_pipeline_contract.py` runs over every pipeline class the library exports. It checks the order of the inputs, that the rest is keyword-only, the defaults of the shared arguments, and that each group is present whole or absent.
- The same file checks the behaviour on dummy pipelines with random weights: one mesh per image, the generator as the only randomness, `latents` overriding it, per-stage settings, `return_dict=False`, and export of the result.

Small helper functions are shared, such as the one that turns a number or a dict into per-stage values. Call logic is not.
