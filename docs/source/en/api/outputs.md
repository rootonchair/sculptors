# Outputs

A pipeline returns an output object: a dataclass with one field per kind of result. The name of a field never depends on `output_type`; a field that was not asked for is `None`.

```python
out = pipe(image=image)
out.meshes[0]                                             # by attribute
meshes, *_ = pipe(image=image, return_dict=False)         # or as a tuple, meshes first
```

| Task | Output class | Fields |
|---|---|---|
| `image-to-3d` | [`ImageTo3DOutput`] | `meshes`, `latents` |
| `mesh-to-mesh`, `mesh-texturing` | [`MeshOutput`] | `meshes`, `reports` |

A model with an intermediate result of its own subclasses the task's output and adds fields for it: [`TripoSGOutput`](pipelines/triposg#sculptors.pipelines.triposg.pipeline_triposg.TripoSGOutput) adds `sdfs`, and [`Trellis2Output`](pipelines/trellis2#sculptors.pipelines.trellis2.pipeline_trellis2.Trellis2Output) adds the decoders' raw output.

## PipelineOutput

[[autodoc]] PipelineOutput

## ImageTo3DOutput

[[autodoc]] ImageTo3DOutput

## MeshOutput

[[autodoc]] MeshOutput
