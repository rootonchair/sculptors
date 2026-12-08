# TripoSG

TripoSG was proposed in [TripoSG: High-Fidelity 3D Shape Synthesis using Large-Scale Rectified Flow Models](https://huggingface.co/papers/2502.06608) by Yangguang Li, Zi-Xin Zou, Zexiang Liu, Dehu Wang, Yuan Liang, Zhipeng Yu, Xingchao Liu, Yuan-Chen Guo, Ding Liang, Wanli Ouyang and Yan-Pei Cao.

The abstract from the paper is:

*Recent advancements in diffusion techniques have propelled image and video generation to unprecedented levels of quality, significantly accelerating the deployment and application of generative AI. However, 3D shape generation technology has so far lagged behind, constrained by limitations in 3D data scale, complexity of 3D data processing, and insufficient exploration of advanced techniques in the 3D domain. Current approaches to 3D shape generation face substantial challenges in terms of output quality, generalization capability, and alignment with input conditions. We present TripoSG, a new streamlined shape diffusion paradigm capable of generating high-fidelity 3D meshes with precise correspondence to input images. Specifically, we propose: 1) A large-scale rectified flow transformer for 3D shape generation, achieving state-of-the-art fidelity through training on extensive, high-quality data. 2) A hybrid supervised training strategy combining SDF, normal, and eikonal losses for 3D VAE, achieving high-quality 3D reconstruction performance. 3) A data processing pipeline to generate 2 million high-quality 3D samples, highlighting the crucial rules for data quality and quantity in training 3D generative models. Through comprehensive experiments, we have validated the effectiveness of each component in our new framework. The seamless integration of these parts has enabled TripoSG to achieve state-of-the-art performance in 3D shape generation. The resulting 3D shapes exhibit enhanced detail due to high-resolution capabilities and demonstrate exceptional fidelity to input images. Moreover, TripoSG demonstrates improved versatility in generating 3D models from diverse image styles and contents, showcasing strong generalization capabilities. To foster progress and innovation in the field of 3D generation, we will make our model publicly available.*

The original code is at [VAST-AI-Research/TripoSG](https://github.com/VAST-AI-Research/TripoSG) and the weights at [VAST-AI/TripoSG](https://huggingface.co/VAST-AI/TripoSG), both under the MIT licence.

## Overview

TripoSG generates the geometry of an object from one image. It does not generate a texture.

A rectified-flow transformer denoises a set of 2048 latent tokens conditioned on DINOv2 image tokens. The VAE decodes the tokens to a signed distance field that can be queried at any point. The pipeline samples that field on a lattice near the surface and extracts a mesh.

| | |
|---|---|
| Task | `image-to-3d` |
| Components | `processor` ([`TripoSGImageProcessor`]), `image_encoder` (`transformers.Dinov2Model`), `transformer` ([`TripoSGTransformer`]), `vae` ([`TripoSGVAE`]), `scheduler` ([`FlowMatchEulerScheduler`]), `background_remover` (optional) |
| Stages | `shape`: 50 steps, guidance scale 7.0 |
| `output_type` | `"mesh"`, `"sdf"`, `"latent"` |
| Download | 8 GB, converted on first load |
| Result | A closed mesh inside `[-1, 1]^3`, without texture |

## Usage

```py
import PIL.Image
import torch
import sculptors as sc

pipe = sc.Pipeline.from_pretrained("VAST-AI/TripoSG").to("cuda")

image = PIL.Image.open("object.png")  # an RGBA cut-out
mesh = pipe(image=image, generator=torch.Generator("cpu").manual_seed(0)).meshes[0]
sc.export_to_glb(mesh, "object.glb")
```

`examples/triposg_image_to_mesh.py` is a command-line version.

> [!TIP]
> Use `torch.float16` on CUDA: a sampling step takes 0.16 s against 1.4 s in float32. On an Apple GPU keep float32.

### From a photo

The original removes the background with RMBG-1.4, whose licence is non-commercial. sculptors offers [`BiRefNet`] (MIT) for the same job.

```py
pipe.background_remover = sc.BiRefNet.from_pretrained("ZhengPeng7/BiRefNet", dtype=torch.float16).to("cuda")
mesh = pipe(image=PIL.Image.open("photo.jpg")).meshes[0]
```

### Resolution and face count

`resolution` is the lattice the surface is extracted on. It does not change the sampling.

```py
preview = pipe(image=image, resolution=256).meshes[0]            # a fast preview
mesh = pipe(image=image, resolution=512, face_count=50_000).meshes[0]
```

Without `face_count`, a mesh has one to two million triangles at resolution 512.

### Extract the surface yourself

```py
latents = pipe(image=image, output_type="latent").latents
grids = pipe.decode_latents(latents, resolution=512)              # sparse signed distance grids
mesh = sc.geom.extract_surface(grids[0])
```

## Differences from the original

- **Surface extraction is the library's own**: near-surface sampling of the field and surface nets, in PyTorch. The original uses a compiled dual marching cubes. From the same latents, the two surfaces are 0.0023–0.0027 apart on average at resolution 512, in a cube 2 wide, which is the resolution of the measurement.
- **The meshes are closed.** On the five test inputs the meshes here have no open edges; the original's have 100–4,800. In exchange, 0.08–0.36% of the edges here are non-manifold, where surfaces touch.
- **The original's meshes are 1.6% smaller** than the field they come from: it places its vertices with a divisor of 512 on a lattice of 504 cells. That is not reproduced.
- **Thin sheets are kept.** On two of the five inputs the mesh here has 8% and 35% more surface than the original's: thin sheets where the field barely crosses zero. The original's extraction stops there and leaves open edges.
- **`vae.encode`** uses its own farthest-point sampling and has not been compared with the original's.

## Results against the original

On five inputs. CUDA is an RTX PRO 6000 with PyTorch 2.7.

| Stage | Apple GPU, float32, 10 steps | CUDA, float32, 50 steps | CUDA, float16, 50 steps |
|---|---|---|---|
| Preprocessing | identical pixels | identical | identical |
| DINOv2 image tokens | 3e-6 relative | identical | identical |
| One transformer call | 8e-7 | 0.4% | identical |
| VAE field at 20,000 points | 4e-6, every sign equal | 0.8–1.2%, 99.9% of signs equal | identical |
| Latents after 3 sampling steps | under 1e-4 | 4e-4 | 3e-4 |
| Shape after all steps: points on the same side of the surface | over 98% | 99.7–99.9% | 99.7–100% |

The float32 column on CUDA is the original's own noise: two float32 calls of the original transformer on the same input differ by 0.4% on that GPU, and in float64 the port and the original agree exactly. See [How models are verified](../../conceptual/parity).

## Speed and memory

With 2048 tokens and guidance on:

| Device and precision | Per sampling step | Extraction at 512 | Peak memory |
|---|---|---|---|
| RTX PRO 6000, float16 | 0.16 s | 0.5 s at 256, 1.1 s at 512, 4.3 s at 1024 | 5.4 GB at 256, 6.0 GB at 512, 12.4 GB at 1024 |
| RTX PRO 6000, float32 | 1.4 s | 18–33 s at 512, measured before the surface sampling fix of 2026-12-04 | 8.4 GB, likewise |
| Apple M-series laptop with 24 GB, float32 | 7 s | 180 s at 512, 100 s at 256, measured before the same fix | not measured |

The float16 figures are for one image, measured alone in a fresh process; sampling by itself peaks at 4.0 GB and the rest is the extraction lattice. A whole default call took 5.0 s at resolution 512 and 4.1 s at 256.

## TripoSGPipeline

[[autodoc]] TripoSGPipeline
    - all
    - __call__
    - remove_background
    - encode_image
    - decode_latents

## TripoSGOutput

[[autodoc]] pipelines.triposg.pipeline_triposg.TripoSGOutput
