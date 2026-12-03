# Image to clean asset

[`ImageToCleanAssetPipeline`] is a composite pipeline: it chains pipelines of different tasks and is itself an image-to-3D pipeline.

It runs an image-to-3D pipeline, then a mesh-to-mesh pipeline on its result, then a mesh-texturing pipeline on that when one is given. Its components are loaded pipelines, passed in the way 🤗 Diffusers takes `controlnet=`.

| Component | Task | Default |
|---|---|---|
| `base` | `image-to-3d` | required |
| `retopology` | `mesh-to-mesh` | [`ClassicalRetopologyPipeline`] |
| `texture` | `mesh-texturing` | none: the result is untextured |

A component of the wrong task is refused when the pipeline is built.

## Usage

```py
import torch
import sculptors as sc

base = sc.Pipeline.from_pretrained("VAST-AI/TripoSG", dtype=torch.float16).to("cuda")
pipe = sc.ImageToCleanAssetPipeline(base)

generator = torch.Generator("cpu").manual_seed(0)
mesh = pipe(image=image, face_count=5000, base_kwargs={"generator": generator}).meshes[0]
```

Arguments for each component's call go in `base_kwargs`, `retopology_kwargs` and `texture_kwargs`:

```py
mesh = pipe(
    image=image,
    face_count=5000,
    base_kwargs={"num_inference_steps": 30, "resolution": 256},
    retopology_kwargs={"hard_budget": True},
).meshes[0]
```

> [!WARNING]
> Retopology changes the faces, so a material made by the base pipeline does not survive it. With TRELLIS.2 or Pixal3D as the base, the result is untextured unless a texturing pipeline is given, and no supported model provides one yet. For a textured mesh with fewer faces, set `face_count` on the base pipeline itself.

## ImageToCleanAssetPipeline

[[autodoc]] ImageToCleanAssetPipeline
    - all
    - __call__
    - from_pretrained
