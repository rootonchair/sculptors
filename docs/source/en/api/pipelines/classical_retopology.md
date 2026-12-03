# Classical retopology

[`ClassicalRetopologyPipeline`] reduces a mesh to a face budget without a learned model. It works on any mesh, has no weights, and is the baseline that learned retopology models are compared with.

It does two things:

1. **Remesh, when needed.** A mesh that is not watertight is rebuilt through a flood-filled signed distance field, with a warning.
2. **Simplify** towards `face_count` by quadric edge collapse.

| | |
|---|---|
| Task | `mesh-to-mesh` |
| Weights | none |
| Components | `processor` ([`MeshProcessor`]), optional |
| Result | `.meshes` at the input's scale and position; `.reports` |

## Usage

```python
import sculptors as sc

retopo = sc.ClassicalRetopologyPipeline()
out = retopo(mesh=sc.load_mesh("scan.stl"), face_count=6000)
print(out.reports[0])                                     # face_count, remeshed, watertight, boundary_edges, ...
sc.export_to_glb(out.meshes[0], "scan_retopo.glb")
```

- **`face_count` is a target.** The collapse keeps the topology, so it can stop above the target; the achieved count is in the report. `hard_budget=True` guarantees it and needs meshoptimizer.
- **`remesh`** is `"auto"` (only when the mesh is not watertight), `True` or `False`. `fill_holes=True` closes boundary loops with triangle fans instead.
- **The material is dropped.** The faces change, so UVs and a material on the input do not survive; the pipeline warns when it drops one.

`examples/retopologize_mesh.py` is a command-line version that also prints surface metrics.

## ClassicalRetopologyPipeline

[[autodoc]] ClassicalRetopologyPipeline
    - all
    - __call__
