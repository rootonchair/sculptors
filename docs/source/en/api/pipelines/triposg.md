# TripoSG

TripoSG generates a mesh from one image. It was proposed in *TripoSG: High-Fidelity 3D Shape Synthesis using Large-Scale Rectified Flow Models* by VAST-AI and released at [VAST-AI-Research/TripoSG](https://github.com/VAST-AI-Research/TripoSG) under the MIT licence. It produces geometry only, without texture.

A rectified-flow transformer denoises a set of 2048 latent tokens conditioned on DINOv2 image tokens. A VAE decodes the tokens to a signed distance field, which is sampled on a lattice and turned into a surface.

| | |
|---|---|
| Task | `image-to-3d` |
| Weights | [VAST-AI/TripoSG](https://huggingface.co/VAST-AI/TripoSG), 8 GB, converted on first load |
| Components | `processor` ([`TripoSGImageProcessor`]), `image_encoder` (`transformers.Dinov2Model`), `transformer` ([`TripoSGTransformer`]), `vae` ([`TripoSGVAE`]), `sampler` ([`FlowMatchEulerSampler`]), optional `background_remover` |
| Stages | `shape`: 50 steps, guidance 7.0 |
| `output_type` | `"mesh"`, `"sdf"`, `"latent"` |
| Result frame | the model's own, inside [-1, 1]^3 |

## Usage

```python
import PIL.Image, torch
import sculptors as sc

pipe = sc.Pipeline.from_pretrained("VAST-AI/TripoSG", dtype=torch.float16).to("cuda")
image = PIL.Image.open("object.png")                      # RGBA cut-out, or give the pipeline a background_remover
mesh = pipe(image=image, generator=torch.Generator("cpu").manual_seed(0)).meshes[0]
sc.export_to_glb(mesh, "object.glb")
```

- **`resolution`** sets the lattice the field is sampled on: 512 as in the original, 256 for a quick preview.
- **`face_count`** simplifies the mesh. Without it the mesh has one to two million triangles at resolution 512.
- **`output_type="sdf"`** returns the sparse signed distance grids in `.sdfs`, to extract the surface yourself with [`geom.extract_surface`].
- **A list of images** is generated as one batch.

`examples/triposg_image_to_mesh.py` is a command-line version.

## What differs from the original

- **Surface extraction is the library's own** (near-surface sampling and surface nets). The original uses a compiled dual marching cubes. The two surfaces are 0.0023–0.0027 apart on average at resolution 512, in a cube 2 wide.
- **The meshes are closed:** 0 open edges on the five test inputs, against 100–4,800 in the original's.
- **The background remover is BiRefNet** (MIT). The original uses RMBG-1.4, whose licence is non-commercial.
- **`vae.encode` uses its own farthest-point sampling** and has not been compared with the original.

## Measurements

Compared with the original on five inputs. On CUDA in float16, single transformer calls and the VAE field are bit-identical; in float32 they differ by the size of that GPU's own run-to-run differences.

| Device and precision | Per sampling step | Extraction at 512 | Peak memory |
|---|---|---|---|
| RTX PRO 6000, float16 | 0.16 s | 1–4 s | 4.3 GB |
| RTX PRO 6000, float32 | 1.4 s | 18–33 s | 8.4 GB |
| Apple M-series laptop, float32 | 7 s | 180 s | not measured |

## TripoSGPipeline

[[autodoc]] TripoSGPipeline
    - all
    - __call__
    - decode_latents

## TripoSGOutput

[[autodoc]] pipelines.triposg.pipeline_triposg.TripoSGOutput

## TripoSGImageProcessor

[[autodoc]] TripoSGImageProcessor
