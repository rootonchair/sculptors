# Mesh and Material

[`Mesh`] is the type every pipeline accepts and returns. A textured mesh is a mesh with a [`Material`].

```python
import sculptors as sc

mesh = sc.load_mesh("model.obj")                          # .obj, .ply, .stl, .glb
print(mesh.num_vertices, mesh.num_faces, mesh.bounds)
mesh = mesh.to("cuda")
sc.export_to_glb(mesh, "model.glb")
```

- **Tensors, not arrays.** `vertices` is (V, 3) float32 and `faces` (F, 3) int64, on any device.
- **`material`** holds PBR textures addressed by `uvs`. It follows the mesh through operations that keep the UVs and is dropped by those that change the faces.
- **`metadata`** records where a mesh came from: the pipeline, the repository, the settings. [`export_to_glb`] writes it into the file.
- **`save` and `load`** keep everything, material and metadata included, in one `.npz` file. Use the exporters for interchange.

`load_mesh` reads geometry and UVs only; it does not read materials back from a GLB.

## Mesh

[[autodoc]] Mesh
    - all

## Material

[[autodoc]] Material

## Loading and exporting

[[autodoc]] load_mesh

[[autodoc]] load_image

[[autodoc]] export_to_glb

[[autodoc]] export_to_obj

[[autodoc]] export_to_ply
