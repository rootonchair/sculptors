# Reduce memory usage

The image-to-3D models are large: TRELLIS.2 has several flow transformers of 30 blocks each, plus two sparse decoders. This guide covers what limits memory in each pipeline and what to do about it. The figures are peak GPU memory measured on an RTX PRO 6000 with PyTorch 2.7.

| Pipeline | Setting | Peak GPU memory |
|---|---|---|
| TripoSG | float16, resolution 256 | 5.4 GB |
| TripoSG | float16, resolution 512 | 6.0 GB |
| TripoSG | float16, resolution 1024 | 12.4 GB |
| TripoSG | float32, resolution 512 | 8.4 GB, measured before the surface sampling fix of 2026-12-04 |
| TRELLIS.2 | `dtype="auto"`, offloading, `"1024_cascade"` | 3–9 GB, depending on the shape |
| TRELLIS.2 | float32, offloading, `"1024_cascade"` | 6–12 GB |
| TRELLIS.2 | offloading, `"1024"` | 15 GB on the one shape measured |
| Pixal3D | `dtype="auto"`, offloading, `"1024_cascade"` | 6–8 GB |
| Pixal3D | `dtype="auto"`, offloading, `"1536_cascade"` | 11 GB |
| TRELLIS (text) | `dtype="auto"`, no offloading | 7–11 GB, depending on the shape |
| TRELLIS (text) | float32, no offloading | 11–17 GB |

## Model offloading

A pipeline holds several models but runs one at a time. [`~Pipeline.enable_model_cpu_offload`] keeps them all on the CPU and moves each to the accelerator only while it runs, so the peak is that of the largest single model and its activations.

```py
import sculptors as sc

pipe = sc.Pipeline.from_pretrained("sculptors-community/TRELLIS.2-4B")
pipe.enable_model_cpu_offload("cuda")
```

Call it in place of `pipe.to("cuda")`, not after it. Set optional components such as `background_remover` first, so that they are offloaded as well.

Use offloading for TRELLIS.2 and Pixal3D. For TripoSG, whose models take 3.7 GB together in float16, it only costs time.

> [!TIP]
> Offloading needs enough CPU memory to hold every model of the pipeline at once.

## Half precision

Loading in half precision halves the memory of the weights and of most activations.

```py
import torch

pipe = sc.Pipeline.from_pretrained("sculptors-community/TripoSG").to("cuda")
```

For TRELLIS.2 and Pixal3D use `dtype="auto"`, which reproduces the mix of precisions the weights were released for. See [Speed and precision](speed).

## Where the peak comes from

Knowing which step sets the peak tells you which argument lowers it.

<hfoptions id="peak">
<hfoption id="TripoSG">

The peak is in surface extraction, not in sampling. Sampling peaks at 4.0 GB in float16, of which 3.7 GB are the weights. Extraction adds the lattice the VAE is queried on, which grows with `resolution`: 1.1 million points at 256, 4.2 million at 512, 16 million at 1024.

| To lower it | Do |
|---|---|
| Fewer lattice points | `resolution=256` |

A smaller `query_chunk_size` in `pipe.decode_latents` did not lower the peak at 1024 in the one measurement taken: the lattice, not the query batch, sets it there.

</hfoption>
<hfoption id="TRELLIS.2 and Pixal3D">

The peak is in the sparse decoders, which upsample the shape to millions of voxels: about 7.5 GB on a shape of 7 million voxels, against 3–4 GB while sampling. It depends on the shape, which is why the table gives ranges.

| To lower it | Do |
|---|---|
| Fewer voxels in the second shape sampling | A lower `max_num_tokens`, which drops the resolution of large shapes |
| A lower resolution | `pipeline_type="512"` |
| No texture decoder | `texture=False` |

</hfoption>
</hfoptions>

## The export step

For TRELLIS.2 and Pixal3D the export step runs on the pipeline's device. It works on a mesh of millions of triangles and on textures of `texture_size^2` texels. To run it on the CPU, ask for the raw output and call the mesh processor's `postprocess` without a device:

```py
out = pipe(image=image, output_type="raw")
raw = out.raw_meshes[0], out.voxel_coords[0], out.voxel_attrs[0], out.resolutions[0]
mesh = pipe.mesh_processor.postprocess(*raw)      # on the CPU: no GPU memory
```

On the CPU the export is much slower: 329 s against 47 s on CUDA for one shape exported to 100,000 faces. It is also repeatable to the bit there, which it is not on CUDA; see [Reproducibility](../using/reproducibility#the-export-step).

## Several images

TripoSG generates a list of images as one batch, so its memory grows with the length of the list. TRELLIS.2 and Pixal3D generate one image after another and hold only the results.

## What is not implemented

Compared with 🤗 Diffusers, the library has no sequential offloading of submodules, no `device_map`, no quantisation and no sharded weight files. Model offloading and half precision are the two tools.
