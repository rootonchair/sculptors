# Gaussians

[`Gaussians`] is the type the `image-to-3dgs` pipelines return: a set of 3D Gaussians (a splat), with the activated values renderers use.

```py
import sculptors as sc

gaussians = pipe(image=image).gaussians[0]
len(gaussians), gaussians.bounds
sc.export_to_ply(gaussians, "object.ply")
```

| Field | Shape | Meaning |
|---|---|---|
| `xyz` | `(N, 3)` | Centres |
| `features_dc` | `(N, 3)` | Degree-0 spherical-harmonic colour: `rgb = 0.5 + 0.28209479 * features_dc` |
| `scaling` | `(N, 3)` | Standard deviations along each Gaussian's axes |
| `rotation` | `(N, 4)` | Unit quaternions `(w, x, y, z)` |
| `opacity` | `(N,)` | Opacities in `[0, 1]` |
| `metadata` | dict | Where the Gaussians came from |

Pipelines return Gaussians y up, inside `[-1, 1]^3`, facing +z, the frame of the meshes. [`~Gaussians.transform`] rotates, scales and moves them, turning their rotations and scales with them. [`export_to_ply`] writes the layout of 3D Gaussian Splatting (logit opacities, log scales) in that format's y-down frame.

[[autodoc]] Gaussians
    - transform
    - to
