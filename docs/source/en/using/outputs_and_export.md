# Outputs and export

A pipeline returns an output object with a `meshes` field. This guide covers what is in it, how to ask for an earlier stage of the result, how to write files, and how to export one generation several times.

## The output object

```py
out = pipe(image=image)
mesh = out.meshes[0]
```

An output is a dataclass. Each kind of result has its own field, and a field that was not asked for is `None`. With `return_dict=False` the call returns the fields as a tuple, `meshes` first.

```py
meshes, *rest = pipe(image=image, return_dict=False)
```

| Task | Output class | Fields |
|---|---|---|
| `image-to-3d` | [`ImageTo3DOutput`] | `meshes`, `latents` |
| `mesh-to-mesh`, `mesh-texturing` | [`MeshOutput`] | `meshes`, `reports` |

## Output types

`output_type` selects how far the pipeline goes. `"mesh"` is the default and gives the finished result. The other values stop earlier, which saves the time of the remaining steps and gives you what they would have consumed.

| `output_type` | Pipelines | Stops after | Field filled |
|---|---|---|---|
| `"mesh"` | all | everything | `meshes` |
| `"latent"` | TripoSG, TRELLIS.2, Pixal3D | the samplings | `latents` |
| `"sdf"` | TripoSG | decoding to a signed distance grid | `sdfs` |
| `"raw"` | TRELLIS.2, Pixal3D | the decoders, before the export step | `raw_meshes`, `voxel_coords`, `voxel_attrs`, `resolutions` |

`pipe.output_types` lists what a pipeline accepts; any other value is an error.

```py
out = pipe(image=image, output_type="latent")
out.meshes is None, out.latents is not None
# (True, True)
```

## The finished mesh

A mesh returned with `output_type="mesh"` is a [`Mesh`] that needs no further work before export.

| Property | Value |
|---|---|
| Position and scale | Inside the cube `[-1, 1]^3` |
| Up axis | y, the glTF convention |
| Device | CPU |
| `uvs`, `material` | Present when the pipeline generated a texture |
| `metadata` | The pipeline, the repository and settings of the call |

```py
print(mesh)
# Mesh(vertices=..., faces=..., uvs, material=['base_color', 'metallic', 'roughness'])
print(mesh.bounds)
print(mesh.metadata)
```

## Write files

| Function | Format | Geometry | UVs and textures | Notes |
|---|---|---|---|---|
| [`export_to_glb`] | binary glTF 2.0 | yes | yes, embedded | The format to prefer. Returns bytes when no path is given |
| [`export_to_obj`] | Wavefront OBJ | yes | yes, as a `.mtl` file and PNG maps next to it | |
| [`export_to_ply`] | binary PLY | yes | no; vertex colours when present | |

```py
import sculptors as sc

sc.export_to_glb(mesh, "object.glb")
sc.export_to_obj(mesh, "object.obj")     # also writes object.mtl and object_base_color.png
data = sc.export_to_glb(mesh)             # bytes
```

To keep a result without loss, including its material and metadata, and read it back as a [`Mesh`]:

```py
mesh.save("object.npz")
mesh = sc.Mesh.load("object.npz")
```

[`load_mesh`] reads OBJ, PLY, STL and GLB files, but only their geometry and UVs: a GLB written by [`export_to_glb`] does not come back with its material.

## Export one generation several times

TRELLIS.2 and Pixal3D generate a raw result, a mesh of millions of triangles with PBR attributes on voxels, and then run an export step that takes about as long as the generation. With the default `output_type="mesh"` that step is part of the call.

To try several face counts or texture sizes, ask for the raw result once and export it yourself with the `postprocess` of the pipeline's mesh processor, a [`Trellis2MeshProcessor`] or a [`Pixal3DMeshProcessor`].

```py
out = pipe(image=image, generator=generator, output_type="raw")

raw = out.raw_meshes[0], out.voxel_coords[0], out.voxel_attrs[0], out.resolutions[0]

preview = pipe.mesh_processor.postprocess(*raw, face_count=20_000, texture_size=1024, device="cuda")
final = pipe.mesh_processor.postprocess(*raw, device="cuda")  # the original's settings: 1,000,000 faces, 4096 px
```

The raw result is also there to use directly:

```py
raw = out.raw_meshes[0]                  # the decoder's mesh, in the model's frame, [-0.5, 0.5]^3
coords = out.voxel_coords[0]             # (N, 3) integer voxel coordinates
attrs = out.voxel_attrs[0]               # (N, 6): base colour, metallic, roughness, alpha
resolution = out.resolutions[0]          # the side of the voxel grid, e.g. 1024
```

> [!WARNING]
> The raw mesh is not ready to use: on the test shapes about 5% of its edges are open and 5% non-manifold, which is why the export step rebuilds it. It is in the model's own frame, not in the frame of a finished mesh; pass `common_frame=False` to `postprocess` to keep a finished mesh in that frame too.

The [TRELLIS.2 page](../api/pipelines/trellis2#the-export-step) describes what the export step does.

## Extract the surface yourself

TripoSG decodes its latents to a signed distance field. `output_type="sdf"` returns it as a sparse grid, to extract the surface with other settings or another method.

```py
grid = pipe(image=image, output_type="sdf").sdfs[0]
mesh = sc.geom.extract_surface(grid)
```

`output_type="latent"` goes one step earlier. Decode the latents at another resolution without sampling again:

```py
latents = pipe(image=image, generator=generator, output_type="latent").latents
preview = sc.geom.extract_surface(pipe.decode_latents(latents, resolution=256)[0])
final = sc.geom.extract_surface(pipe.decode_latents(latents, resolution=512)[0])
```
