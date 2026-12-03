# Quicktour

This page generates a mesh from an image, exports it, and reduces its face count. Every image-to-3D pipeline is used the same way, so the first example works with any of them.

## Generate a mesh

[`Pipeline.from_pretrained`] reads the pipeline class from the repository and loads its components. The call returns an output object whose `meshes` field holds one finished [`Mesh`] per image.

```python
import PIL.Image, torch
import sculptors as sc

pipe = sc.Pipeline.from_pretrained("VAST-AI/TripoSG", dtype=torch.float16).to("cuda")
image = PIL.Image.open("object.png")                      # an RGBA cut-out: its alpha channel is the object mask

mesh = pipe(image=image, generator=torch.Generator("cpu").manual_seed(0)).meshes[0]
sc.export_to_glb(mesh, "object.glb")
```

The first load downloads the original weights and converts them, which takes a few minutes; later loads read the converted folder.

Randomness comes from `generator` only; there is no `seed` argument. Noise is drawn on the CPU, so a seed gives the same starting noise on every device.

## Use a photo

For an image without an alpha channel, give the pipeline a background remover. It runs only on images that have no mask of their own.

```python
pipe.background_remover = sc.BiRefNet.from_pretrained("ZhengPeng7/BiRefNet").to("cuda")
mesh = pipe(image=PIL.Image.open("photo.jpg")).meshes[0]
```

## Get a textured mesh

TRELLIS.2 and Pixal3D also generate PBR textures. The call is the same; the mesh comes back with a `material`, and [`export_to_glb`] writes it.

```python
pipe = sc.Pipeline.from_pretrained("microsoft/TRELLIS.2-4B", dtype="auto")   # the precision the weights were released for
pipe.enable_model_cpu_offload("cuda")                                        # one model on the GPU at a time
mesh = pipe(image=image, generator=torch.Generator("cpu").manual_seed(0)).meshes[0]
print(mesh)                                                                  # Mesh(vertices=..., faces=..., uvs, material=[...])
sc.export_to_glb(mesh, "object.glb")
```

## Chain tasks

A pipeline of one task takes what a pipeline of another returns, because both use [`Mesh`]. Here a mesh-to-mesh pipeline reduces the generated mesh to 5,000 faces.

```python
retopo = sc.ClassicalRetopologyPipeline()
out = retopo(mesh=mesh, face_count=5000)
print(out.reports[0])                                     # achieved face count, topology checks
sc.export_to_glb(out.meshes[0], "object_low.glb")
```

Retopology changes the faces, so the result has no UVs and no material.

## The one-liner

[`pipeline`] builds a pipeline by task and accepts file paths.

```python
to_3d = sc.pipeline("image-to-3d", "VAST-AI/TripoSG", device="cuda")
mesh = to_3d("cutout.png")

clean = sc.pipeline("mesh-to-mesh")("scan.obj", face_count=6000)
```

## Control the sampling

Pipelines with a denoising loop take the arguments below under the same names. `pipe.stages` lists a pipeline's samplings; a setting takes one value for all of them or a dict naming stages.

```python
print(pipe.stages)                                        # ('structure', 'shape', 'shape_hr', 'texture') for TRELLIS.2

mesh = pipe(
    image=image,
    num_inference_steps={"shape": 20, "shape_hr": 20},    # the other samplings keep the released 12
    guidance_scale=6.0,
    generator=torch.Generator("cpu").manual_seed(0),
    callback_on_step_end=lambda pipe, stage, step, timestep, data: print(stage, step),
).meshes[0]
```

See the [pipelines overview](api/pipelines/overview) for the full contract.
