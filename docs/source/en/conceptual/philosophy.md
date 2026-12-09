# Philosophy

sculptors gives open 3D generation models one API. Its design follows 🤗 Diffusers closely, on purpose: people who know that library should find nothing surprising here. This page states the principles and where 3D forced a different choice.

## One API across models

Every model of a task is called the same way and returns the same type.

```py
mesh = pipe(image=image, generator=generator).meshes[0]
sc.export_to_glb(mesh, "object.glb")
```

Those two lines work for every image-to-3D pipeline. A model keeps the arguments that are its own, such as TripoSG's `resolution` or Pixal3D's `fov`, but the names it shares with other models mean the same thing everywhere. See [Tasks and the call contract](tasks).

## A model is supported when it is verified

A port that runs is not a port that is right. A model is listed as supported only when a parity test compares it with its original repository, stage by stage, on fixed inputs with stored noise. The documentation reports what was measured, on which device, and what was not checked. See [How models are verified](parity).

The same rule applies to claims in the documentation: a figure is a measurement with its conditions, and a comparison made by eye is labelled as one.

## The authors' weights, unchanged

The models keep the parameter names and layouts of the original checkpoints, so the released weights load as they are. Conversion rewrites configs and renames folders; it does not touch tensors. This keeps the question "is this the same model?" answerable.

## No compiled extensions from the original repositories

The original repositories of 3D models depend on CUDA extensions for sparse convolution, attention, surface extraction, mesh processing and rasterisation. They are the main reason those repositories are hard to install and limited to one platform.

Here each of those operations has an implementation in PyTorch, NumPy or SciPy. That makes some steps slower than the originals, and the documentation says by how much where it was measured. The base install has one compiled dependency, `pyfqmr`, which ships prebuilt wheels.

## Simple over easy

The library follows PyTorch and 🤗 Diffusers in preferring explicit behaviour:

- **Devices are yours to manage.** A pipeline loads on the CPU in float32 unless told otherwise, and moves only when you call [`~Pipeline.to`] or [`~Pipeline.enable_model_cpu_offload`].
- **Randomness is yours to manage.** There is no `seed` argument and no global seeding; a `torch.Generator` is the only source of noise.
- **Errors over silent corrections.** An unknown `output_type`, a stage name the pipeline does not have, or a component of the wrong task raises. An argument a pipeline cannot use is absent from its signature, not accepted and ignored.
- **Warnings where a default hides a loss.** Using a whole image as the object, remeshing a mesh that is not watertight, and dropping a material during retopology each warn.

## Self-contained pipelines over shared abstractions

As in 🤗 Diffusers, every pipeline writes its own `__call__`, and no call logic is shared through a base class or a mixin. [`Pipeline`] provides loading, saving and device handling; the task classes name a task and nothing more.

This costs some repetition: the handling of per-stage settings is written in each pipeline that has stages. It buys pipelines that can be read from top to bottom and changed without affecting another model. What keeps them alike is a test, not inheritance: `tests/test_pipeline_contract.py` checks every pipeline against its task.

The same applies to models: one file per architecture family, with its building blocks in the file.

## Where 3D differs from images

- **The result type is the library's own.** An image pipeline returns PIL images. There is no equivalent standard for meshes or Gaussian splats, so the library defines [`Mesh`] and [`Gaussians`]: the mesh pipelines accept and return meshes, the `image-to-3dgs` pipelines return Gaussians.
- **A call can run several samplings.** A 3D pipeline may sample a structure, then a shape, then a texture. Those are named stages, and the settings and the callback are aware of them.
- **A finished result needs geometry processing.** The decoders of the voxel models output millions of triangles with open edges. Turning that into a usable asset means rebuilding, simplifying, unwrapping and baking. That step is part of the pipeline by default, and can be skipped with `output_type="raw"`.
- **Results have a frame.** Meshes from different models must line up, so a finished mesh has a stated scale and up axis.

## What the library does not do

- **Training.** The pipelines are for inference; `__call__` runs without gradients.
- **Radiance fields.** Meshes and Gaussian splats have types in the library; radiance fields do not.
- **Rendering.** There is a rasteriser for texture baking, not a renderer.
