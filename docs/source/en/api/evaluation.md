# Evaluation

`sculptors.eval` measures a mesh: its topology, and how close its surface is to a reference. The surface metrics are computed on points sampled uniformly by area on both meshes.

```py
import sculptors as sc

low = sc.geom.decimate(mesh, face_count=10_000)
metrics = sc.eval.evaluate_mesh(low, target=mesh, target_face_count=10_000)
```

| Metric | Meaning | Better |
|---|---|---|
| `chamfer_l2` | The sum of the two mean squared distances between the surfaces | lower |
| `chamfer_l1` | The mean of the two mean distances | lower |
| `f_score` | The harmonic mean of the fractions of points within `f_threshold` of the other surface | higher |
| `normal_consistency` | The mean absolute cosine between normals at matched points | higher |

Distances are in the units of the meshes. Normalise two meshes to the same cube before comparing results across models.

## evaluate_mesh

[[autodoc]] eval.evaluate_mesh

## surface_metrics

[[autodoc]] eval.surface_metrics
