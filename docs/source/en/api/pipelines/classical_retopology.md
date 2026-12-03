# Classical retopology

[`ClassicalRetopologyPipeline`] reduces a mesh to a face budget without a learned model. It has no weights, works on any mesh, and is the baseline that learned retopology models are compared with.

It does two things:

1. **Remesh, when needed.** A mesh that is not watertight is rebuilt as a closed surface through a flood-filled signed distance field. Open sheets become thin solids.
2. **Simplify** towards `face_count` by quadric edge collapse.

| | |
|---|---|
| Task | `mesh-to-mesh` |
| Components | `processor` ([`MeshProcessor`]), optional |
| Weights | none |
| Result | `meshes` at the scale and position of the input; `reports` |

## Usage

```py
import sculptors as sc

retopo = sc.ClassicalRetopologyPipeline()
out = retopo(mesh=sc.load_mesh("scan.stl"), face_count=6000)

print(out.reports[0])
sc.export_to_glb(out.meshes[0], "scan_retopo.glb")
```

`examples/retopologize_mesh.py` is a command-line version that also prints surface metrics.

### The report

Each mesh comes with a report:

| Key | Meaning |
|---|---|
| `face_count` | The number of triangles achieved |
| `target_face_count` | The number asked for |
| `remeshed` | Whether the mesh was rebuilt first |
| `watertight` | Whether every edge of the result has exactly two faces |
| `boundary_edges`, `non_manifold_edges`, `connected_components` | Topology counts of the result |

### A face budget is a target

The collapse keeps the topology of the mesh, so it can stop above `face_count`. `hard_budget=True` adds a pass that ignores topology and guarantees `faces <= face_count`. It needs meshoptimizer, which the `fast` extra installs.

```py
out = retopo(mesh=mesh, face_count=6000, hard_budget=True)
```

### Meshes that are not watertight

| `remesh` | Behaviour |
|---|---|
| `"auto"` (default) | Rebuild only a mesh that is not watertight, with a warning |
| `True` | Always rebuild |
| `False` | Never rebuild |

`fill_holes=True` closes boundary loops with triangle fans in place of rebuilding, which keeps the rest of the surface as it is. `resolution` sets the grid of the rebuild; detail finer than a cell is lost.

> [!WARNING]
> The faces of the result are new, so UVs and a material on the input are not carried over. The pipeline warns when it drops a material.

## ClassicalRetopologyPipeline

[[autodoc]] ClassicalRetopologyPipeline
    - all
    - __call__
    - from_pretrained
