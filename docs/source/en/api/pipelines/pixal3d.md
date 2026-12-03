# Pixal3D

Pixal3D generates a mesh with PBR textures whose shape lines up with the input image. It was released by Tencent ARC at [TencentARC/Pixal3D](https://github.com/TencentARC/Pixal3D) under the MIT licence.

Pixal3D is [TRELLIS.2](trellis2) with one change to the conditioning: every voxel token also receives the image features found where that voxel lands in the picture, for a pinhole camera in front of the object. The decoders are the same files as TRELLIS.2's, and [`Pixal3DPipeline`] is a subclass of [`Trellis2Pipeline`].

| | |
|---|---|
| Task | `image-to-3d` |
| Weights | [TencentARC/Pixal3D](https://huggingface.co/TencentARC/Pixal3D) (single-view files), 24 GB, converted on first load |
| Image encoder | DINOv3, a gated repository: accept its licence first |
| Components | those of [`Trellis2Pipeline`] without the 512 texture model, plus `feature_upsampler` ([`NAFUpsampler`]) |
| Stages | `structure`, `shape`, `shape_hr`, `texture`, with TRELLIS.2's defaults |
| `output_type` | `"mesh"`, `"raw"`, `"latent"` |
| Result frame | y up, inside [-1, 1]^3 |

## Usage

```python
import math
import PIL.Image, torch
import sculptors as sc

pipe = sc.Pipeline.from_pretrained("TencentARC/Pixal3D", dtype="auto")
pipe.enable_model_cpu_offload("cuda")
mesh = pipe(image=PIL.Image.open("cutout.png"), fov=math.radians(40),
            generator=torch.Generator("cpu").manual_seed(0)).meshes[0]
sc.export_to_glb(mesh, "out.glb")
```

`examples/pixal3d_image_to_glb.py` is a command-line version.

## The camera

- **`fov`** is the horizontal field of view of the camera that took the picture, in radians. The model was trained with the true one. Without the argument the original's default of 49 degrees is assumed.
- **`mesh_scale`** is the size of the object relative to the unit cube.
- **The camera distance** follows from the two: the middle slice of the cube spans the image.

<Tip warning={true}>

The original estimates the field of view from the image with MoGe-2. That estimator is not ported, so pass `fov` when you know it; a wrong value misaligns the shape with the picture.

</Tip>

## What differs from TRELLIS.2

| | TRELLIS.2 | Pixal3D |
|---|---|---|
| Conditioning | image tokens | global tokens, plus image features projected onto each voxel |
| Default `pipeline_type` | `"1024_cascade"` | `"1536_cascade"`; `"1024_cascade"` is the only other type |
| Crop of the object | tight | 10% margin |
| Extra component | none | `feature_upsampler` |

Everything else on the [TRELLIS.2 page](trellis2) applies: the precision, the raw output, the export step and the stage methods.

## What differs from the original

- **No compiled extension.** The original upsamples the image features with NAF through the NATTEN extension. Here that attention is plain PyTorch and is evaluated only at the pixels the voxels project to.
- **No camera estimation.** See above.
- **Single view only.** The multi-view weights and pipeline are not ported.
- **Export orientation.** The final rotation of the original's export was reproduced from its code and has not been checked against an original GLB.

## Measurements

Compared with the original on five images on an RTX PRO 6000, each step fed with the original's output of the step before.

| Step | Released precision | float32 |
|---|---|---|
| Preprocessed image, image tokens, structure-stage projection | equal | equal |
| NAF upsampling and the projected features of the later stages | within 4e-7 | within 4e-7 |
| One call of each of the four flow models | equal | 0.6–2.6% |
| Latents after each full sampling | equal | 0.3–18% |
| Structure voxels | identical | 95–99% overlap |

Generation takes 31–43 s with `"1024_cascade"` and 73 s with `"1536_cascade"`; peak memory with offloading is 6–11 GB.

## Pixal3DPipeline

[[autodoc]] Pixal3DPipeline
    - all
    - __call__
    - encode_image
    - project_features

## Pixal3DOutput

[[autodoc]] pipelines.pixal3d.pipeline_pixal3d.Pixal3DOutput
