# Mesh and Material

[`Mesh`] is the type every pipeline accepts and returns, and the type the geometry functions work on. A textured mesh is a mesh with a [`Material`].

```py
import sculptors as sc

mesh = sc.load_mesh("model.obj")
print(mesh)
# Mesh(vertices=..., faces=...)
print(mesh.bounds)

mesh = mesh.to("cuda")
sc.export_to_glb(mesh, "model.glb")
```

| Field | Shape | Meaning |
|---|---|---|
| `vertices` | `(V, 3)` float32 | Positions |
| `faces` | `(F, 3)` int64 | Vertex indices of each triangle |
| `normals` | `(V, 3)`, optional | Vertex normals |
| `uvs` | `(V, 2)`, optional | Texture coordinates; `v = 0` is the first row of a texture |
| `vertex_attrs` | dict of `(V, C)`, optional | Further per-vertex attributes, such as `"color"` |
| `material` | [`Material`], optional | PBR textures addressed by `uvs` |
| `metadata` | dict | Where the mesh came from |

## Materials

A [`Material`] holds PBR maps as tensors of shape `(height, width, channels)` in `[0, 1]`: `base_color`, `metallic`, `roughness` and `alpha`. A map that is `None` is absent.

```py
mesh = pipe(image=image).meshes[0]          # from TRELLIS.2 or Pixal3D
mesh.material.base_color.shape
# torch.Size([2048, 2048, 3])
```

The material follows the mesh through operations that keep the UVs, such as [`~Mesh.to`] and [`~Mesh.transformed`]. Operations that change the faces, such as simplification and retopology, return a mesh without it.

## Metadata

`metadata` records where a mesh came from: the pipeline, the repository it was loaded from, the library version and settings of the call. [`export_to_glb`] writes it into the file, under `asset.extras.metadata`.

## Save and load without loss

The exporters are for interchange. To keep a mesh exactly, with its material and metadata:

```py
mesh.save("object.npz")
mesh = sc.Mesh.load("object.npz")
```

## Mesh

[[autodoc]] Mesh
    - all

## Material

[[autodoc]] Material
