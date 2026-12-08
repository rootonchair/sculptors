# Image-to-3D

An image-to-3D pipeline takes a picture of one object and returns a mesh of it. This guide helps you choose a model, prepare the image, and read the result. Everything here applies to every pipeline of the task; the differences between models are in the tables.

```py
import PIL.Image
import torch
import sculptors as sc

pipe = sc.Pipeline.from_pretrained("sculptors-community/TripoSG").to("cuda")
mesh = pipe(image=PIL.Image.open("object.png")).meshes[0]
sc.export_to_glb(mesh, "object.glb")
```

## Choose a model

| | [TripoSG](../api/pipelines/triposg) | [TRELLIS.2](../api/pipelines/trellis2) | [Pixal3D](../api/pipelines/pixal3d) |
|---|---|---|---|
| Result | geometry | geometry and PBR textures | geometry and PBR textures |
| Representation | a set of latent tokens decoded to a signed distance field | latents on sparse voxels | latents on sparse voxels |
| Relation to the image | the model's canonical pose | the model's canonical pose | aligned with the image, as seen by its camera |
| Download | 8 GB | 15 GB, plus the gated DINOv3 | 24 GB, plus the gated DINOv3 |
| Peak GPU memory | 6.0 GB in float16 | 3–9 GB with offloading | 6–11 GB with offloading |
| Generation time on an RTX PRO 6000 | 5 s for a default call | 37–60 s, plus about 48 s of export | 31–73 s, plus the export |
| Surface | closed | closed after the export step | closed after the export step |

The figures are measurements on one GPU, reported on each pipeline's page with their conditions.

- Choose **TripoSG** for geometry alone, for the smallest download, or for a machine without a CUDA GPU.
- Choose **TRELLIS.2** for a textured asset.
- Choose **Pixal3D** when the result must match the picture closely, and you know or can guess the camera's field of view.

## Prepare the image

The models were trained on an object alone, centred, on a flat background. The pipeline's processor produces that from your image, but it needs to know which pixels are the object. It looks, in this order, for:

1. the alpha channel of the image, when the image is a cut-out;
2. a mask from the pipeline's `background_remover` component;
3. nothing: the whole image is used, with a warning.

<hfoptions id="image">
<hfoption id="a cut-out">

An RGBA image whose alpha channel marks the object is used directly.

```py
image = PIL.Image.open("cutout.png")
assert image.mode == "RGBA"
mesh = pipe(image=image).meshes[0]
```

Open the file with `PIL.Image.open`. [`load_image`] converts to RGB and would drop the alpha channel.

</hfoption>
<hfoption id="a photo">

Give the pipeline a background remover. [`BiRefNet`] is supported and has an MIT licence.

```py
pipe.background_remover = sc.BiRefNet.from_pretrained("ZhengPeng7/BiRefNet", dtype=torch.float16).to("cuda")
mesh = pipe(image=PIL.Image.open("photo.jpg")).meshes[0]
```

With [`~Pipeline.enable_model_cpu_offload`], set the remover before enabling offloading, so that it is offloaded too.

</hfoption>
<hfoption id="your own mask">

Any object with a `predict_masks` method is a background remover, so you can supply masks from another tool.

```py
class MyMasks:
    def predict_masks(self, images):  # list of (3, H, W) tensors in [0, 1]
        return [my_segmenter(image) for image in images]  # list of (H, W) tensors in [0, 1]

pipe.background_remover = MyMasks()
```

</hfoption>
</hfoptions>

A good input has the whole object in frame, lit evenly, seen slightly from above or from the front. An alpha channel that is opaque everywhere counts as no mask.

To see what the model is given, run the processor yourself:

```py
inputs = pipe.image_processor(images=image)
inputs.pixel_values.shape   # the normalised crop
inputs.masks.shape          # the object mask after the crop
```

## Several images

Pass a list to get one mesh per image, in order. Each image is a separate object; this is not multi-view input.

```py
meshes = pipe(image=[image_a, image_b]).meshes
```

TripoSG generates a list as one batch, so memory grows with its length. TRELLIS.2 and Pixal3D generate one image after another, so memory does not grow and time does.

## The result

`meshes[0]` is a [`Mesh`] that is ready to export:

- It lies inside the cube `[-1, 1]^3`, y up, whichever model made it. This was checked by eye on one result of each model.
- It is on the CPU.
- With TRELLIS.2 and Pixal3D it has `uvs` and a `material` with base colour, metallic and roughness textures.
- Its `metadata` records the pipeline and the settings.

Set `face_count` for a triangle budget. TripoSG returns one to two million triangles at its default resolution unless you set it; TRELLIS.2 and Pixal3D return up to 1,000,000 by default, the target of the original's export; pass a smaller `face_count` for a lighter file and a faster export.

```py
mesh = pipe(image=image, face_count=50_000).meshes[0]
```

> [!WARNING]
> The direction the object faces is each model's own and has not been unified. TripoSG and TRELLIS.2 generate in a canonical pose; Pixal3D generates the object as the camera sees it.

## Model-specific arguments

| Pipeline | Argument | Meaning |
|---|---|---|
| TripoSG | `resolution` | The lattice the surface is extracted on: 512 by default, 256 for a preview |
| TRELLIS.2 | `pipeline_type` | `"512"`, `"1024"`, `"1024_cascade"` (default) or `"1536_cascade"`: the resolution of the shape and how it is reached |
| Pixal3D | `fov` | The horizontal field of view of the camera, in radians. Defaults to 49 degrees |
| TRELLIS.2, Pixal3D | `texture`, `texture_size` | Whether to generate a texture, and its size in pixels |

[Controlling generation](controlling_generation) covers the arguments that steer the sampling.
