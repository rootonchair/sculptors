# Running a pipeline stage by stage

A pipeline call runs every stage with the settings the model was released with. The stages are also public methods. Call them yourself to change a setting the call does not expose, to reuse the result of an early stage, or to stop in the middle.

This guide uses [`Trellis2Pipeline`], which has the most stages. [`Pixal3DPipeline`] has the same methods.

## The stages of TRELLIS.2

```py
import PIL.Image
import torch
import sculptors as sc

pipe = sc.Pipeline.from_pretrained("microsoft/TRELLIS.2-4B", dtype="auto")
pipe.enable_model_cpu_offload("cuda")
image = PIL.Image.open("object.png")
generator = torch.Generator("cpu").manual_seed(0)
```

**1. Encode the image.** The 512 models are conditioned on the image at 512 pixels, and the 1024 models at 1024.

```py
cond = pipe.encode_image(image, 512)
cond_hr = pipe.encode_image(image, 1024)
```

**2. Structure.** Sample the structure latent and decode it to the occupied voxels of a 32^3 grid.

```py
coords, structure_latent = pipe.sample_structure(cond, 32, generator=generator)
print(coords.shape)
# torch.Size([N, 3])
```

**3. Shape.** Sample the shape latent on those voxels. Passing `cond_hr` makes it a cascade: 512 first, then 1024 on the voxels the 512 result points at.

```py
slat, resolution = pipe.sample_shape(cond, coords, cond_hr, resolution=1024, generator=generator)
```

**4. Decode the shape** to the raw mesh. `subs` records which voxels the decoder subdivided; the texture decoder follows it.

```py
raw_mesh, subs, _ = pipe.decode_shape(slat, resolution)
```

**5. Texture.** Sample the texture latent on the voxels of the shape, conditioned on it, and decode it.

```py
tex_slat = pipe.sample_texture(cond_hr, slat, generator=generator)
voxel_coords, voxel_attrs = pipe.decode_texture(tex_slat, subs)
```

**6. Export.** Put the pieces in an output object and run the export step.

```py
from sculptors.pipelines.trellis2.pipeline_trellis2 import Trellis2Output

out = Trellis2Output(raw_meshes=[raw_mesh], voxel_coords=[voxel_coords], voxel_attrs=[voxel_attrs], resolutions=[resolution])
mesh = out.postprocess(device="cuda")
sc.export_to_glb(mesh, "object.glb")
```

These six steps are what `pipe(image=image, generator=generator)` does for the `"1024_cascade"` type.

## Settings only the stage methods expose

The original sets three more sampling settings per stage. The stage methods take them; the pipeline call does not.

| Setting | Meaning | Structure | Shape | Texture |
|---|---|---|---|---|
| `guidance_rescale` | How far the guided prediction is rescaled to the spread of the conditional one | 0.7 | 0.5 | 0.0 |
| `guidance_interval` | The range of noise levels in which guidance is applied | (0.6, 1.0) | (0.6, 1.0) | (0.6, 0.9) |
| `shift` | The timestep shift of the schedule | 5.0 | 3.0 | 3.0 |

```py
coords, _ = pipe.sample_structure(cond, 32, guidance_interval=(0.0, 1.0), shift=3.0, generator=generator)
```

## Reuse an early stage

The structure decides the overall shape, and the later stages fill it in. Sample the structure once and try several shapes or textures on it.

```py
coords, _ = pipe.sample_structure(cond, 32, generator=torch.Generator("cpu").manual_seed(0))

for seed in range(3):
    g = torch.Generator("cpu").manual_seed(seed)
    slat, resolution = pipe.sample_shape(cond, coords, generator=g)   # one sampling at 512
    raw_mesh, subs, _ = pipe.decode_shape(slat, resolution)
```

## Geometry without texture

A pipeline that holds only some components can run the stages it has. To skip the texture, pass `texture=False` to the call, or stop after `decode_shape` when working stage by stage. The export step then returns a mesh without UVs or material.

```py
mesh = pipe(image=image, texture=False).meshes[0]
```

## TripoSG

TripoSG has one sampling, so its call has little to take apart. What is useful is to separate sampling from surface extraction:

```py
latents = pipe(image=image, generator=generator, output_type="latent").latents
grids = pipe.decode_latents(latents, resolution=512)
mesh = sc.geom.extract_surface(grids[0])
```
