# Image to clean asset

[`ImageToCleanAssetPipeline`] is a composite: it runs an image-to-3D pipeline, a mesh-to-mesh pipeline on its result, and optionally a mesh-texturing pipeline on that. It is itself an image-to-3D pipeline.

Its components are loaded pipelines, passed in the way 🤗 Diffusers takes `controlnet=`.

| Component | Task | Default |
|---|---|---|
| `base` | `image-to-3d` | required |
| `retopology` | `mesh-to-mesh` | [`ClassicalRetopologyPipeline`] |
| `texture` | `mesh-texturing` | none: the result is untextured |

## Usage

```python
import torch
import sculptors as sc

base = sc.Pipeline.from_pretrained("VAST-AI/TripoSG", dtype=torch.float16).to("cuda")
pipe = sc.ImageToCleanAssetPipeline(base)
mesh = pipe(image=image, face_count=5000, base_kwargs={"generator": torch.Generator("cpu").manual_seed(0)}).meshes[0]
```

Arguments for each component's call go in `base_kwargs`, `retopology_kwargs` and `texture_kwargs`.

<Tip warning={true}>

Retopology changes the faces, so a material made by the base pipeline does not survive it. With TRELLIS.2 or Pixal3D as the base, the result is untextured unless a texturing pipeline is given, and no supported model provides one yet.

</Tip>

## ImageToCleanAssetPipeline

[[autodoc]] ImageToCleanAssetPipeline
    - all
    - __call__
