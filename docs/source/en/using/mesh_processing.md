# Working with meshes

Every pipeline takes and returns [`Mesh`], and the functions in `sculptors.geom` do too. This guide covers the mesh type, chaining tasks, and the geometry functions you are most likely to need around a generation.

## The mesh type

A [`Mesh`] holds `vertices` and `faces` as tensors, on any device, with optional `normals`, `uvs`, per-vertex attributes, a `material` and `metadata`.

```py
import sculptors as sc

mesh = sc.load_mesh("model.glb")          # also .obj, .ply, .stl
print(mesh.num_vertices, mesh.num_faces)
print(mesh.bounds)                         # (2, 3): the corners of the bounding box

mesh = mesh.to("cuda")
normals = mesh.vertex_normals()
areas = mesh.face_areas()
bigger = mesh.transformed(scale=2.0, offset=[0.0, 1.0, 0.0])
```

Build one from your own arrays:

```py
import torch

mesh = sc.Mesh(vertices=torch.rand(100, 3), faces=torch.randint(0, 100, (50, 3)))
```

## Post-process a mesh

Finishing a mesh is post-processing, and it lives on a processor, as `VaeImageProcessor.postprocess` does in 🤗 Diffusers. [`MeshProcessor.postprocess`] closes a mesh that is not watertight by rebuilding it through a signed distance field, simplifies it to a face budget, and can report on the result. It has no weights and works on any mesh.

```py
processor = sc.MeshProcessor()
low, reports = processor.postprocess(sc.load_mesh("scan.stl"), face_count=5000, return_reports=True)
reports[0]["face_count"], reports[0]["watertight"], reports[0]["remeshed"]
```

The generating pipelines have one as `pipe.mesh_processor` and call it for `face_count`. The two lines below give the same kind of result:

```py
pipe = sc.Pipeline.from_pretrained("VAST-AI/TripoSG", dtype=torch.float16).to("cuda")

low = pipe(image=image, face_count=5000).meshes[0]
low = pipe.mesh_processor.postprocess(pipe(image=image).meshes[0], face_count=5000)
```

Each model has a mesh processor of its own, built on the one for its decoder's output: an [`SDFMeshProcessor`] for TripoSG, which also extracts the surface from the field, and a [`DualGridMeshProcessor`] for TRELLIS.2 and Pixal3D, which also builds the raw mesh, unwraps and bakes the textures; see [Outputs and export](outputs_and_export).

> [!WARNING]
> Simplification changes the faces, so the UVs and the material of a textured mesh do not survive it; [`MeshProcessor.postprocess`] warns when it drops a material. For a textured mesh with fewer faces, set `face_count` on the generating pipeline, which simplifies before it unwraps and bakes.

## Reduce the face count

[`MeshProcessor.postprocess`] does this in one call. The functions it is built on are available directly.

```py
low = sc.geom.decimate(mesh, face_count=10_000)
```

[`~geom.decimate`] is quadric edge collapse. It keeps the topology, which has two consequences:

- It can stop above the target.
- On a mesh with open borders or non-manifold edges it stops far above the target. Rebuild such a mesh first:

```py
closed = sc.geom.watertight(mesh, resolution=256)
low = sc.geom.decimate(closed, face_count=10_000)
```

[`~geom.watertight`] rebuilds a mesh as a closed surface through a signed distance field. Thin open sheets become thin solids, and detail finer than a grid cell is lost.

## Check a mesh

```py
report = sc.geom.topology_report(mesh)
report["watertight"], report["boundary_edges"], report["non_manifold_edges"], report["connected_components"]
```

| Function | Does |
|---|---|
| [`~geom.topology_report`] | Counts open and non-manifold edges and connected components |
| [`~geom.is_watertight`] | Whether every edge has exactly two faces |
| [`~geom.fill_holes`] | Closes boundary loops with triangle fans |
| [`~geom.remove_small_components`] | Drops floating specks |
| [`~geom.merge_vertices`] | Welds duplicate vertices |

## Unwrap UVs

```py
unwrapped = sc.geom.uv_unwrap(mesh)
unwrapped.uvs.shape
```

[`~geom.uv_unwrap`] picks a method by the size of the mesh: xatlas, when it is installed and the mesh has at most 50,000 faces, and a box projection otherwise. The box projection takes seconds at any size but cuts intricate shapes into many charts.

## Compare two meshes

`sculptors.eval` measures how close a mesh is to a reference, on points sampled on both surfaces. This is how a simplified mesh is checked against the original.

```py
metrics = sc.eval.evaluate_mesh(low, target=mesh, target_face_count=10_000)
metrics["chamfer_l1"], metrics["f_score"], metrics["normal_consistency"]
```

Distances are in the units of the meshes, so normalise both to the same cube when comparing across models.

## From a mesh to model inputs

[`MeshProcessor`] turns a mesh into the sparse signed distance band that SDF-based models and steps consume, and remembers the normalisation so that a result can be mapped back.

```py
processor = sc.MeshProcessor(resolution=256)
inputs = processor(meshes=mesh)

inputs.sdf            # a SparseTensor with the signed distance
inputs.sdf_grids[0]   # the same as an SDFGrid
restored = inputs.transform.undo(sc.geom.extract_surface(inputs.sdf_grids[0]))
```
