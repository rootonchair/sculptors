# Pixal3D

Pixal3D was proposed in [Pixal3D: Pixel-Aligned 3D Generation from Images](https://huggingface.co/papers/2605.10922) by Dong-Yang Li, Wang Zhao, Yuxin Chen, Wenbo Hu, Meng-Hao Guo, Fang-Lue Zhang, Ying Shan and Shi-Min Hu.

The abstract from the paper is:

*Recent advances in 3D generative models have rapidly improved image-to-3D synthesis quality, enabling higher-resolution geometry and more realistic appearance. Yet fidelity, which measures pixel-level faithfulness of the generated 3D asset to the input image, still remains a central bottleneck. We argue this stems from an implicit 2D-3D correspondence issue: most 3D-native generators synthesize shape in canonical space and inject image cues via attention, leaving pixel-to-3D associations ambiguous. To tackle this issue, we draw inspiration from 3D reconstruction and propose Pixal3D, a pixel-aligned 3D generation paradigm for high-fidelity 3D asset creation from images. Instead of generating in a canonical pose, Pixal3D directly generates 3D in a pixel-aligned way, consistent with the input view. To enable this, we introduce a pixel back-projection conditioning scheme that explicitly lifts multi-scale image features into a 3D feature volume, establishing direct pixel-to-3D correspondence without ambiguity. We show that Pixal3D is not only scalable and capable of producing high-quality 3D assets, but also substantially improves fidelity, approaching the fidelity level of reconstruction. Furthermore, Pixal3D naturally extends to multi-view generation by aggregating back-projected feature volumes across views. Finally, we show pixel-aligned generation benefits scene synthesis, and present a modular pipeline that produces high-fidelity, object-separated 3D scenes from images. Pixal3D for the first time demonstrates 3D-native pixel-aligned generation at scale, and provides a new inspiring way towards high-fidelity 3D generation of object or scene from single or multi-view images.*

The original code is at [TencentARC/Pixal3D](https://github.com/TencentARC/Pixal3D) and the weights at [TencentARC/Pixal3D](https://huggingface.co/TencentARC/Pixal3D), both under the MIT licence.

## Overview

Pixal3D generates a mesh with PBR textures whose shape lines up with the input image, as the camera that took it sees the object.

It is [TRELLIS.2](trellis2) with one change to the conditioning. In TRELLIS.2 every voxel token attends to the image tokens. In Pixal3D every voxel token also receives the image features found at the pixel the voxel projects to, for a pinhole camera in front of the object. From the shape stage on, these are DINOv3 patch features concatenated with the same features upsampled by NAF.

The decoders are the same files as TRELLIS.2's. [`Pixal3DPipeline`] is a pipeline of its own, with the stage methods of [`Trellis2Pipeline`] copied into it, as 🤗 Diffusers does between related pipelines. Only the single-view model is ported.

| | |
|---|---|
| Task | `image-to-3d` |
| Components | Those of [`Trellis2Pipeline`] without `texture_transformer_512`, with a [`Pixal3DImageProcessor`] as `image_processor`, plus `feature_upsampler` ([`NAFUpsampler`]). The `mesh_processor` is a [`Pixal3DMeshProcessor`] |
| Stages | `structure`, `shape`, `shape_hr`, `texture`: 12 steps each; guidance scale 7.5, texture unguided |
| `output_type` | `"mesh"`, `"raw"`, `"latent"` |
| Download | 22 GB, the NAF upsampler included, plus the DINOv3 encoder from its own gated repository |
| Result | A closed mesh of up to 1,000,000 faces with 4096 px PBR textures, the settings of TRELLIS.2's export, y up inside `[-1, 1]^3` |

> [!WARNING]
> The image encoder is DINOv3, whose repository is gated. Accept its licence on the Hub and run `hf auth login` before the first load.

## Usage

```py
import math
import PIL.Image
import torch
import sculptors as sc

pipe = sc.Pipeline.from_pretrained("sculptors-community/Pixal3D")
pipe.enable_model_cpu_offload("cuda")

image = PIL.Image.open("cutout.png")
mesh = pipe(image=image, fov=math.radians(40), generator=torch.Generator("cpu").manual_seed(0)).meshes[0]
sc.export_to_glb(mesh, "out.glb")
```

`examples/pixal3d_image_to_glb.py` is a command-line version.

Everything on the [TRELLIS.2 page](trellis2) about the precision, per-stage settings, the raw output and the export step applies here too.

## The camera

The model projects voxels into the image, so it needs to know the camera.

| Argument | Meaning | Default |
|---|---|---|
| `fov` | The horizontal field of view of the camera that took the picture, in radians | 0.8576 (49 degrees), the original's default |
| `mesh_scale` | The size of the object relative to the unit cube | 1.0 |

The camera distance follows from the two: it is the distance at which the middle slice of the cube spans the width of the image.

> [!WARNING]
> The original estimates the field of view from the image with MoGe-2. That estimator is not ported. Pass `fov` when you know it: the model was trained with the true value, and a wrong one misaligns the shape with the picture.

For a phone photo, the field of view can be read from the EXIF data of the file: with a focal length `f` and a sensor width `w` in the same unit, `fov = 2 * atan(w / (2 * f))`.

## Differences from TRELLIS.2

| | TRELLIS.2 | Pixal3D |
|---|---|---|
| Conditioning | image tokens | global tokens, plus image features projected onto each voxel |
| Extra component | none | `feature_upsampler` |
| `pipeline_type` | four types, `"1024_cascade"` by default | `"1536_cascade"` (default) or `"1024_cascade"` |
| Crop of the object | tight | 10% wider |
| Voxels of the cascade's second sampling | floored onto the coarser grid | rounded onto its nodes |
| Extra arguments | none | `fov`, `mesh_scale` |

## Differences from the original

- **No compiled extension.** The original upsamples the image features with NAF through the NATTEN extension. Here that neighbourhood attention is plain PyTorch, and it is evaluated only at the pixels the voxels project to.
- **No camera estimation.** `fov` is an argument.
- **Single view only.** The multi-view weights and pipeline are not ported.
- **Export orientation.** The original exports through TRELLIS.2's conversion and then turns the result half a turn about the vertical axis. That was reproduced from its code and has not been checked against a file exported by the original.

## Results against the original

On five images, on an RTX PRO 6000 with PyTorch 2.7, each step fed with the original's output of the step before.

| Step | Released precision (`dtype="auto"`) | float32 |
|---|---|---|
| Preprocessed image, image tokens, structure-stage projection | equal | equal |
| NAF upsampling and the projected features of the later stages | within 4e-7 | within 4e-7 |
| One call of each of the four flow models | equal | 0.6–2.6% |
| Latents after each full sampling | equal | 0.3–18% |
| Structure voxels | identical | 95–99% overlap |

The float32 differences are the size of that GPU's own run-to-run differences in float32. The decoders were not measured again: they are TRELLIS.2's files.

## Speed and memory

Measured on three images, in the released precision with offloading:

| `pipeline_type` | Generation | Peak GPU memory |
|---|---|---|
| `"1024_cascade"` | 31–43 s | 6–8 GB |
| `"1536_cascade"` | 73 s | 11 GB |

The export step adds 38–53 s. A default call with `"1024_cascade"`, generation and export together, took 67 s on one image, with a peak of 5.6 GB.

## Pixal3DPipeline

[[autodoc]] Pixal3DPipeline
    - all
    - __call__
    - remove_background
    - encode_image
    - project_features
    - sample_structure
    - sample_shape
    - decode_shape
    - sample_texture
    - decode_texture

## Pixal3DOutput

[[autodoc]] pipelines.pixal3d.pipeline_pixal3d.Pixal3DOutput
