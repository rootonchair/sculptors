# Reproducibility

Generation starts from random noise, so two calls give two different shapes unless you control that noise. This guide covers how to get the same result again, and how far "the same" goes across devices and precisions.

## Generator

Pass a `torch.Generator` to fix the noise. There is no `seed` argument: the generator is the only source of randomness in a pipeline.

```py
import torch

generator = torch.Generator("cpu").manual_seed(0)
mesh = pipe(image=image, generator=generator).meshes[0]
```

A generator has a state that is consumed as it is used, so the same object gives different noise on a second call. Create or reseed it before each call you want to repeat.

```py
for _ in range(3):
    generator = torch.Generator("cpu").manual_seed(0)
    mesh = pipe(image=image, generator=generator).meshes[0]   # the same mesh each time
```

> [!TIP]
> Use a CPU generator. The pipelines draw noise on the generator's device and then move it, so a CPU generator gives the same starting noise on every device. A CUDA generator gives noise that depends on the GPU.

## One generator per image

With a list of images, a single generator is consumed in order, so the result for an image depends on its position in the list. Pass a list of generators to give each image its own.

```py
generators = [torch.Generator("cpu").manual_seed(seed) for seed in (0, 1)]
meshes = pipe(image=[image_a, image_b], generator=generators).meshes
```

## Starting noise

`latents` passes the starting noise directly, in place of drawing it. Use it to reproduce the noise of another implementation, or to vary one stage while keeping the others.

<hfoptions id="latents">
<hfoption id="TripoSG">

One tensor of shape `(batch_size, num_tokens, 64)`.

```py
noise = torch.randn(1, 2048, 64, generator=torch.Generator("cpu").manual_seed(0))
mesh = pipe(image=image, latents=noise).meshes[0]
```

</hfoption>
<hfoption id="TRELLIS.2 and Pixal3D">

A dict naming stages, for a single image. A stage that is not named draws its noise from `generator`.

```py
noise = {"structure": torch.randn(1, 8, 16, 16, 16, generator=torch.Generator("cpu").manual_seed(0))}

a = pipe(image=image, latents=noise, generator=torch.Generator("cpu").manual_seed(1)).meshes[0]
b = pipe(image=image, latents=noise, generator=torch.Generator("cpu").manual_seed(2)).meshes[0]
# a and b have the same occupied voxels and differ in the detail of the shape and in the texture
```

The noise of the later stages has one row per voxel, so its shape depends on the result of the structure stage.

</hfoption>
</hfoptions>

## How reproducible is a result

The same call on the same machine with the same precision does not always give the same bits. What to expect was measured on an RTX PRO 6000:

| Setting | Result of repeating a call |
|---|---|
| TRELLIS.2 with `dtype="auto"`, `output_type="raw"` | Identical: the same raw mesh and the same voxels, bit for bit |
| TRELLIS.2 with `dtype="auto"`, finished mesh | Not identical: the export step on CUDA is not repeatable to the bit. See below |
| TripoSG in float16 | Identical: the same mesh, vertex for vertex |
| Any model in float32 on CUDA | Not identical: two calls of the same model on the same input differ by about 0.4% to 1.4%, and the sampling loop amplifies that |
| Across devices (CUDA, Apple GPU, CPU) | The same starting noise, but different rounding: similar shapes, not the same vertices |

Sampling amplifies small differences. For TripoSG, changing the starting noise by one part in a million moves the final latents by several percent. The shapes that result are close: over 98% of sampled points keep the same side of the surface.

So for a repeatable asset, fix the generator, the precision and the device, and keep the exported file. For a test, compare shapes with a tolerance, not vertex by vertex; [`evaluate_mesh`](../api/evaluation) gives surface metrics for that.

## The export step

Sampling and decoding are repeatable in the released precision, so the same seed gives the same raw output. The export step of TRELLIS.2 and Pixal3D is repeatable on the CPU and not on CUDA.

Measured on one shape, exporting the same raw output twice to 100,000 faces:

| Device of the export | Two exports of the same raw output | Time per export |
|---|---|---|
| CUDA | Close, not identical: 99,896 and 99,902 faces | 47 s |
| CPU | Identical: the same vertices and the same texture | 329 s |

Which step differs on CUDA has not been isolated. The face counts differ by a few triangles in 100,000, so the two meshes describe the same surface.

For a result that is the same to the bit, generate with `output_type="raw"` and export on the CPU:

```py
out = pipe(image=image, generator=torch.Generator("cpu").manual_seed(0), output_type="raw")
raw = out.raw_meshes[0], out.voxel_coords[0], out.voxel_attrs[0], out.resolutions[0]
mesh = pipe.mesh_processor.postprocess(*raw)   # no device: runs on the CPU
```

For TripoSG everything after sampling is repeatable on CUDA: the same seed gave the same mesh twice.
