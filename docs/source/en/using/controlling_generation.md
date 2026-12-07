# Controlling generation

The image-to-3D models generate by denoising: they start from noise and take a number of steps towards a shape, steered by the image. This guide covers the arguments that control that process. They have the same names on every pipeline that has a denoising loop.

## Steps and guidance

`num_inference_steps` is the number of denoising steps. More steps cost proportionally more time. `guidance_scale` is the strength of classifier-free guidance: above 1, each step also evaluates the model without the image and pushes the result away from that prediction, which doubles the cost of a guided step.

```py
mesh = pipe(image=image, num_inference_steps=30, guidance_scale=5.0).meshes[0]
```

The defaults are the settings each model was released with, and those are the settings the parity tests cover.

| Pipeline | Steps | Guidance scale |
|---|---|---|
| TripoSG | 50 | 7.0 |
| TRELLIS.2, Pixal3D | 12 per sampling | 7.5 for structure and shape; none for texture |

## Stages

TRELLIS.2 and Pixal3D run several samplings in one call. Each is a stage, and `pipe.stages` names them.

```py
print(pipe.stages)
# ('structure', 'shape', 'shape_hr', 'texture')
```

| Stage | What it samples |
|---|---|
| `structure` | Which voxels of a coarse grid are occupied |
| `shape` | The shape latent on those voxels |
| `shape_hr` | In the cascade types only: the shape latent again, at the final resolution |
| `texture` | The texture latent on the voxels of the shape |

`num_inference_steps` and `guidance_scale` take one value or a dict that names stages.

<hfoptions id="stages">
<hfoption id="one value">

One number of steps applies to every sampling.

```py
mesh = pipe(image=image, num_inference_steps=20).meshes[0]
```

One guidance scale applies to the structure and shape samplings. The texture sampling is unguided in the original, and a single number leaves it so.

```py
mesh = pipe(image=image, guidance_scale=6.0).meshes[0]
```

</hfoption>
<hfoption id="a dict">

A dict sets the stages it names and leaves the others at the model's defaults.

```py
mesh = pipe(
    image=image,
    num_inference_steps={"shape": 20, "shape_hr": 20},   # structure and texture keep 12
    guidance_scale={"texture": 2.0},                      # turns guidance on for the texture
).meshes[0]
```

A name that is not one of the pipeline's stages is an error.

</hfoption>
</hfoptions>

TripoSG has a single stage, `shape`. It takes plain numbers, and accepts `{"shape": ...}` so that code written for a multi-stage pipeline also runs with it.

> [!TIP]
> The original TRELLIS.2 also sets a guidance rescale, a guidance interval and a timestep shift per stage. They are not arguments of the call. To change them, call the stage methods: see [Running a pipeline stage by stage](stage_by_stage).

## Resolution and size

The models differ in how the level of detail is set.

<hfoptions id="resolution">
<hfoption id="TripoSG">

`resolution` is the lattice the signed distance field is sampled on before the surface is extracted. It changes the detail of the mesh and the extraction time, not the sampling.

```py
preview = pipe(image=image, resolution=256).meshes[0]
final = pipe(image=image, resolution=512).meshes[0]
```

</hfoption>
<hfoption id="TRELLIS.2">

`pipeline_type` selects one of the original's four configurations.

| `pipeline_type` | Shape samplings | Use |
|---|---|---|
| `"512"` | one, at 512 | the fastest |
| `"1024_cascade"` (default) | 512, then 1024 on the voxels the first result points at | the original's default |
| `"1536_cascade"` | 512, then up to 1536 | the most detail |
| `"1024"` | one, at 1024, on a finer structure | not compared with the original as a whole |

```py
mesh = pipe(image=image, pipeline_type="512").meshes[0]
```

`max_num_tokens` caps the number of voxels of the cascade's second sampling. When a shape exceeds it, the resolution drops in steps of 128.

</hfoption>
<hfoption id="Pixal3D">

`pipeline_type` is `"1536_cascade"` (the default) or `"1024_cascade"`. `fov` and `mesh_scale` describe the camera; see the [Pixal3D page](../api/pipelines/pixal3d#the-camera).

</hfoption>
</hfoptions>

## The finished mesh

Three arguments control the result after sampling, and do not change what is generated.

| Argument | Meaning | Pipelines |
|---|---|---|
| `face_count` | The number of triangles of the result | all |
| `texture` | Whether to run the texture stage | TRELLIS.2, Pixal3D |
| `texture_size` | The side of the baked textures in pixels | TRELLIS.2, Pixal3D |

To try several of these on one generation without sampling again, ask for the raw output and export it yourself; see [Outputs and export](outputs_and_export#export-one-generation-several-times).

## The scheduler

The scheduler is a component and can be replaced. [`FlowMatchHeunScheduler`] is a second-order scheduler with the same interface; it calls the model twice per step.

```py
pipe.scheduler = sc.FlowMatchHeunScheduler.from_config(pipe.scheduler.config)
```

> [!WARNING]
> The pipelines are compared with their originals using the Euler scheduler they were released with. TRELLIS.2 and Pixal3D reproduce the original bit for bit only with [`FlowMatchEulerScheduler`].
