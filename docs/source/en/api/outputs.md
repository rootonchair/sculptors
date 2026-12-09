# Outputs

Pipelines, models and schedulers all return output objects: dataclasses with one field per kind of result, which inherit from [`BaseOutput`]. Every call that returns one also takes `return_dict=False`, to return a plain tuple instead.

This page covers the outputs of the pipelines. The outputs of the models are listed in the [models overview](models/overview#outputs), and [`SchedulerOutput`] with the [schedulers](schedulers).

```py
out = pipe(image=image)
out.meshes[0]                                        # by attribute
out["meshes"][0]                                     # by name
meshes, *rest = pipe(image=image, return_dict=False) # or as a tuple, meshes first
```

The name of a field never depends on `output_type`. The argument selects how far the pipeline goes and which field is filled; a field that was not asked for is `None`.

| Task | Output class | Fields |
|---|---|---|
| `image-to-3d` | [`ImageTo3DOutput`] | `meshes`, `latents` |
| `image-to-3dgs` | [`ImageTo3DGSOutput`] | `gaussians`, `latents` |
| `text-to-3d` | [`TextTo3DOutput`] | `meshes`, `latents` |
| `mesh-to-mesh`, `mesh-texturing` | [`MeshOutput`] | `meshes`, `reports` |

A model with an intermediate result of its own subclasses the task's output and adds fields for it:

| Output class | Adds | With |
|---|---|---|
| [`~pipelines.triposg.pipeline_triposg.TripoSGOutput`] | `sdfs` | `output_type="sdf"` |
| [`~pipelines.trellis2.pipeline_trellis2.Trellis2Output`] | `raw_meshes`, `voxel_coords`, `voxel_attrs`, `resolutions` | `output_type="raw"` |
| [`~pipelines.pixal3d.pipeline_pixal3d.Pixal3DOutput`] | the same fields as `Trellis2Output` | `output_type="raw"` |
| [`~pipelines.trellis.pipeline_trellis_text_to_3d.TrellisOutput`] | `raw_meshes` | `output_type="raw"` |
| [`~pipelines.idol.pipeline_idol.IdolOutput`] | `cameras`, the predicted view of each image | every `output_type` |

See [Outputs and export](../using/outputs_and_export) for how to use each.

## BaseOutput

[[autodoc]] BaseOutput
    - to_tuple

## ImageTo3DOutput

[[autodoc]] ImageTo3DOutput

## ImageTo3DGSOutput

[[autodoc]] ImageTo3DGSOutput

## TextTo3DOutput

[[autodoc]] TextTo3DOutput

## MeshOutput

[[autodoc]] MeshOutput
