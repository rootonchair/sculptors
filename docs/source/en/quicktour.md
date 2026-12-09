# Quickstart

sculptors turns an image into a 3D mesh in three lines: load a pipeline, call it, export the result. This page walks through that, then through the two things most people do next: getting a textured mesh, and reducing its face count.

Before you start, [install](installation) the library with the `transformers` extra.

## Generate a mesh

A [`Pipeline`] bundles everything a task needs: the models, the scheduler and the image processor. [`~Pipeline.from_pretrained`] reads which pipeline class a repository holds and loads its components.

```py
import PIL.Image
import torch
import sculptors as sc

pipe = sc.Pipeline.from_pretrained("sculptors-community/TripoSG").to("cuda")
```

The first load downloads the weights (8 GB for TripoSG) from the converted repository. [Loading pipelines](using/loading#where-the-weights-come-from) lists which converted repositories are public and how to convert the original weights yourself.

Call the pipeline with an image. The result has a `meshes` field with one [`Mesh`] per image.

```py
image = PIL.Image.open("object.png")  # an RGBA cut-out: its alpha channel is the object mask
generator = torch.Generator("cpu").manual_seed(0)

mesh = pipe(image=image, generator=generator).meshes[0]
print(mesh)
# Mesh(vertices=..., faces=...)

sc.export_to_glb(mesh, "object.glb")
```

Every image-to-3D pipeline is called this way and returns `meshes`, whichever model is behind it.

> [!TIP]
> Randomness comes from `generator` only; there is no `seed` argument. See [Reproducibility](using/reproducibility).

## Start from a photo

The models expect the object alone. An image with an alpha channel is taken as a cut-out. For a photo, give the pipeline a background remover: it runs only on images that have no mask of their own.

```py
pipe.background_remover = sc.BiRefNet.from_pretrained("ZhengPeng7/BiRefNet", dtype=torch.float16).to("cuda")
mesh = pipe(image=PIL.Image.open("photo.jpg"), generator=generator).meshes[0]
```

Without an alpha channel and without a background remover, the whole image is treated as the object and the pipeline warns about it.

## Get a textured mesh

TripoSG generates geometry only. TRELLIS.2 and Pixal3D also generate PBR textures. The call is the same; the mesh comes back with a `material`, and [`export_to_glb`] writes it.

```py
pipe = sc.Pipeline.from_pretrained("sculptors-community/TRELLIS.2-4B")
pipe.enable_model_cpu_offload("cuda")

mesh = pipe(image=image, generator=torch.Generator("cpu").manual_seed(0)).meshes[0]
print(mesh)
# Mesh(vertices=..., faces=..., uvs, material=['base_color', 'metallic', 'roughness'])

sc.export_to_glb(mesh, "object.glb")
```

Two things in this snippet matter for TRELLIS.2:

- The models load in the precision their authors run them in (`dtype="auto"`, the default), which is two to three times faster than float32.
- [`~Pipeline.enable_model_cpu_offload`] keeps one model on the GPU at a time. The models of TRELLIS.2 do not fit together on most GPUs.

> [!WARNING]
> TRELLIS.2 and Pixal3D use the gated DINOv3 encoder. Accept its licence on the Hub and log in first; see [Installation](installation#gated-weights).

## Reduce the face count

Every image-to-3D pipeline takes `face_count`, the triangle budget of the result:

```py
mesh = pipe(image=image, generator=generator, face_count=5000).meshes[0]
```

To reduce a mesh the pipeline already returned, use the pipeline's mesh processor. For TripoSG that is an [`SDFMeshProcessor`], whose `postprocess` simplifies the mesh to the budget and can report on the result.

```py
low, reports = pipe.mesh_processor.postprocess(mesh, face_count=5000, return_reports=True)

print(reports[0]["face_count"], reports[0]["watertight"])
sc.export_to_glb(low, "object_low.glb")
```

Simplification changes the faces, so the result has no UVs and no material. For a mesh that did not come from a pipeline, call `sc.geom.decimate(mesh, face_count=5000)`; see [Working with meshes](using/mesh_processing).

## The one-liner

[`pipeline`] builds a pipeline by task and takes file paths directly.

```py
to_3d = sc.pipeline("image-to-3d", "sculptors-community/TripoSG", device="cuda")
mesh = to_3d("cutout.png")
```

No task has a default model yet, so the repository or folder is always given.

## Next steps

- [Image-to-3D](using/image_to_3d) compares the models and explains how to prepare the image.
- [Controlling generation](using/controlling_generation) covers steps, guidance and the per-stage settings of the multi-stage models.
- [Outputs and export](using/outputs_and_export) covers the file formats, the intermediate results and exporting one generation several times.
- [Reduce memory usage](optimization/memory) gives the measured memory of each model.
