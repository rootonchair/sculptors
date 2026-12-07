# Outputs

Every pipeline returns an output object: a dataclass with one field per kind of result. Outputs inherit from [`PipelineOutput`].

```py
out = pipe(image=image)
out.meshes[0]                                        # by attribute
meshes, *rest = pipe(image=image, return_dict=False) # or as a tuple, meshes first
```

The name of a field never depends on `output_type`. The argument selects how far the pipeline goes and which field is filled; a field that was not asked for is `None`.

| Task | Output class | Fields |
|---|---|---|
| `image-to-3d` | [`ImageTo3DOutput`] | `meshes`, `latents` |
| `text-to-3d` | [`TextTo3DOutput`] | `meshes`, `latents` |
| `mesh-to-mesh`, `mesh-texturing` | [`MeshOutput`] | `meshes`, `reports` |

A model with an intermediate result of its own subclasses the task's output and adds fields for it:

| Output class | Adds | With |
|---|---|---|
| [`~pipelines.triposg.pipeline_triposg.TripoSGOutput`] | `sdfs` | `output_type="sdf"` |
| [`~pipelines.trellis2.pipeline_trellis2.Trellis2Output`] | `raw_meshes`, `voxel_coords`, `voxel_attrs`, `resolutions`, and the `postprocess` method | `output_type="raw"` |
| [`~pipelines.pixal3d.pipeline_pixal3d.Pixal3DOutput`] | the same as `Trellis2Output` | `output_type="raw"` |

See [Outputs and export](../using/outputs_and_export) for how to use each.

## PipelineOutput

[[autodoc]] PipelineOutput
    - to_tuple

## ImageTo3DOutput

[[autodoc]] ImageTo3DOutput

## TextTo3DOutput

[[autodoc]] TextTo3DOutput

## MeshOutput

[[autodoc]] MeshOutput
