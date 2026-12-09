# TRELLIS.2

TRELLIS.2 was proposed in [Native and Compact Structured Latents for 3D Generation](https://huggingface.co/papers/2512.14692) by Jianfeng Xiang, Xiaoxue Chen, Sicheng Xu, Ruicheng Wang, Zelong Lv, Yu Deng, Hongyuan Zhu, Yue Dong, Hao Zhao, Nicholas Jing Yuan and Jiaolong Yang.

The abstract from the paper is:

*Recent advancements in 3D generative modeling have significantly improved the generation realism, yet the field is still hampered by existing representations, which struggle to capture assets with complex topologies and detailed appearance. This paper present an approach for learning a structured latent representation from native 3D data to address this challenge. At its core is a new sparse voxel structure called O-Voxel, an omni-voxel representation that encodes both geometry and appearance. O-Voxel can robustly model arbitrary topology, including open, non-manifold, and fully-enclosed surfaces, while capturing comprehensive surface attributes beyond texture color, such as physically-based rendering parameters. Based on O-Voxel, we design a Sparse Compression VAE which provides a high spatial compression rate and a compact latent space. We train large-scale flow-matching models comprising 4B parameters for 3D generation using diverse public 3D asset datasets. Despite their scale, inference remains highly efficient. Meanwhile, the geometry and material quality of our generated assets far exceed those of existing models. We believe our approach offers a significant advancement in 3D generative modeling.*

The original code is at [microsoft/TRELLIS.2](https://github.com/microsoft/TRELLIS.2) and the weights at [microsoft/TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B), both under the MIT licence.

## Overview

TRELLIS.2 generates a mesh with PBR textures from one image. Three flow-matching stages run on voxels:

1. **Structure.** A flow transformer on a dense 16^3 grid generates a latent that is decoded to the occupied voxels of a coarse grid.
2. **Shape.** A flow transformer generates a latent on those voxels. A sparse decoder turns it into a grid 16 times finer, holding a flexible dual grid from which the mesh is built. In the cascade types this is done at 512, then again at 1024 or 1536 on the voxels the first result points at.
3. **Texture.** A flow transformer generates a second latent on the same voxels, conditioned on the shape latent. A sparse decoder turns it into base colour, metallic, roughness and alpha on the surface voxels.

An export step then turns the decoders' output into a finished mesh.

| | |
|---|---|
| Task | `image-to-3d` |
| Components | `image_processor` ([`Trellis2ImageProcessor`]), `image_encoder` (`transformers.DINOv3ViTModel`), `structure_transformer`, `shape_transformer_512`, `shape_transformer_1024`, `texture_transformer_512`, `texture_transformer_1024` ([`Trellis2FlowTransformer`]), `structure_decoder` ([`Trellis2StructureDecoder`]), `shape_decoder`, `texture_decoder` ([`Trellis2SparseDecoder`]), `scheduler` ([`FlowMatchEulerScheduler`]), `background_remover` (optional) |
| Stages | `structure`, `shape`, `shape_hr`, `texture`: 12 steps each; guidance scale 7.5, texture unguided |
| `output_type` | `"mesh"`, `"raw"`, `"latent"` |
| Download | 14 GB, plus the DINOv3 encoder from its own gated repository |
| Result | A closed mesh of up to 1,000,000 faces with 4096 px PBR textures, the settings of the original's export, y up inside `[-1, 1]^3` |

> [!WARNING]
> The image encoder is DINOv3, whose repository `facebook/dinov3-vitl16-pretrain-lvd1689m` is gated. Accept its licence on the Hub and run `hf auth login` before the first load.

## Usage

```py
import PIL.Image
import torch
import sculptors as sc

pipe = sc.Pipeline.from_pretrained("sculptors-community/TRELLIS.2-4B")
pipe.enable_model_cpu_offload("cuda")

image = PIL.Image.open("object.png")  # an RGBA cut-out
mesh = pipe(image=image, generator=torch.Generator("cpu").manual_seed(0)).meshes[0]
sc.export_to_glb(mesh, "object.glb")
```

`examples/trellis2_image_to_glb.py` is a command-line version that also removes the background of a photo.

> [!TIP]
> The default, `dtype="auto"`, loads the precision the weights were released for and is two to three times faster than float32. [`~Pipeline.enable_model_cpu_offload`] is needed on most GPUs: the models do not fit together. See [Speed and precision](../../optimization/speed) and [Reduce memory usage](../../optimization/memory).

### Pipeline types

`pipeline_type` selects one of the original's four configurations.

| `pipeline_type` | Samplings | Notes |
|---|---|---|
| `"1024_cascade"` (default) | structure, shape at 512, shape at 1024, texture | The original's default |
| `"1536_cascade"` | structure, shape at 512, shape at up to 1536, texture | The resolution drops in steps of 128 when the voxels exceed `max_num_tokens` |
| `"512"` | structure, shape at 512, texture | The fastest |
| `"1024"` | structure on a 64^3 grid, shape at 1024, texture | Ran on one photo (65 s, 15 GB peak). Each model it uses was compared with the original; the type as a whole was not |

```py
mesh = pipe(image=image, pipeline_type="512").meshes[0]
```

### Per-stage settings

```py
mesh = pipe(
    image=image,
    num_inference_steps={"shape": 20, "shape_hr": 20},
    guidance_scale=6.0,                 # structure and shape; the texture stays unguided
).meshes[0]
```

See [Controlling generation](../../using/controlling_generation#stages).

### Geometry only

```py
mesh = pipe(image=image, texture=False).meshes[0]   # no UVs, no material
```

## The export step

The decoders output a mesh of 3 to 20 million triangles with PBR attributes on voxels. On the test shapes about 5% of that mesh's edges are open and 5% non-manifold. [`Trellis2MeshProcessor.postprocess`], the post-processing of the pipeline's `mesh_processor`, turns it into a finished mesh in five steps:

1. **Rebuild** the mesh as a closed surface on a 512^3 grid. No edge collapse gets through the open edges otherwise. Thin sheets come out as thin solids, about one grid cell thicker.
2. **Simplify** to `face_count` triangles, 1,000,000 by default as in the original's export, and drop floating specks.
3. **Pull back**, only when asked: `project=0.5` moves the vertices half of the way back to the raw surface, which undoes most of the thickening. The original's export does not do this, so the default is 0.
4. **Unwrap.** Above 50,000 faces a box projection is used. It takes seconds at any size.
5. **Bake** base colour, metallic and roughness from the voxels, reading each texel at the closest point of the raw mesh, as the original does.

The result is turned y up, as the original's export does, and scaled by two into `[-1, 1]^3`.

The default call runs this step. To run it yourself, several times or with other settings, ask for the raw output:

```py
out = pipe(image=image, generator=generator, output_type="raw")
raw = out.raw_meshes[0], out.voxel_coords[0], out.voxel_attrs[0], out.resolutions[0]
mesh = pipe.mesh_processor.postprocess(*raw, face_count=50_000, texture_size=4096, device="cuda")
```

> [!TIP]
> The box projection cuts intricate shapes into many charts: about 30,000 on the two test shapes, filling a third of the atlas. Use `texture_size=4096` for close-ups.

A few details of the steps:

- `remesh=None` skips the rebuild. Simplification then falls back to vertex clustering, which breaks thin parts such as stems apart.
- Below 50,000 faces the unwrap uses xatlas when it is installed, which gives fewer seams. Above that the box projection is used: xatlas did not finish in 100 minutes on a mesh of 1.5 million faces.
- Simplification at these sizes uses meshoptimizer when it is installed, and otherwise `pyfqmr`, a base dependency. If no edge-collapse simplifier can be imported, [`~geom.decimate`] warns and falls back to vertex clustering, which tears holes into the mesh.

## Differences from the original

- **No compiled extension.** The original needs CUDA extensions for sparse convolution, attention, mesh processing and rasterisation. The sparse convolution, the rebuild, the simplification call, the unwrap and the baking here are the library's own.
- **The export is a different algorithm with the same goal.** The original fills holes and remeshes with its mesh extension; the steps above replace that. Reading the voxels and baking agree numerically with the original. The exported meshes differ in triangulation and UV layout.
- **The frame of the result** is scaled by two relative to the original's export, to match the other models of the library. `postprocess(common_frame=False)` keeps the model's frame.
- **A list of images** is accepted and generated one after another. The original takes one image.

## Results against the original

On five inputs, on an RTX PRO 6000 with PyTorch 2.7.

| Check | Released precision (`dtype="auto"`) | float32 |
|---|---|---|
| Preprocessing | identical pixels | identical pixels |
| Structure stage: one flow call | within 1e-6 | 2e-6 (Apple GPU) |
| One call of a shape or texture flow model | identical, bit for bit | 0.6–1.4%; the same call repeated differs from itself by as much |
| The three samplings, 12 steps each, from the same noise | identical, bit for bit | texture latent within 0.4–0.7% |
| Whole cascade from the 512 noise | the same 1024 voxels in 4 cases, one voxel of 18,730 apart in the fifth | 98–99% of the 1024 voxels in common |
| Shape decoder, from the same latent | values 4–9% apart, 99.5–99.9% of edge flags and voxels equal | values within 0.1–0.3% |
| Mesh | vertices 0.001–0.003 voxels apart on average | vertices 3e-7 to 4e-6 voxels apart |
| PBR voxels, from the same latent | 2e-4 mean difference | 1e-4 mean difference |

The decoder difference in the released precision is float16 rounding: the library's float32 decoder is as far from the original's float16 output as its float16 decoder is. The two sum the 27 taps of a convolution in a different order.

Two conditions of the reference run: the original's sparse convolution kernels did not compile on the test machine, so it ran its plain PyTorch path; and its attention went through PyTorch's `scaled_dot_product_attention`, because the extension it uses has no half-precision kernel for that GPU.

The export was compared on a bust generated with two pipeline types:

| Check | Result |
|---|---|
| Reading the voxels at 200,000 points of the raw surface | within 5e-7 of the original |
| The library's baking on the original's exported mesh and UVs | 0.003 mean difference from the original's texture; 0.01% of texels differ by more than 0.1 |
| Whole export, same face budget and texture size | no visible difference in four views; compared by eye |

## Speed and memory

| | Released precision | float32 |
|---|---|---|
| Generation, `"1024_cascade"` | 37–60 s | 100–170 s |
| Peak GPU memory with offloading | 3–9 GB | 6–12 GB |

At the default settings, which are those of the original's export (1,000,000 faces, 4096 px textures), the export of two shapes of 12 and 15 million raw faces takes 52–55 s, with 5–5.5 GB of GPU memory and 27–28 GB of RAM at the peak. At 200,000 faces and 2048 px it takes 47–48 s and 4 GB. The original's export takes 31–42 s on a bust of 19–22 million raw faces.

A default call, generation and export together, took 73 s on one image whose raw mesh had 14.7 million faces, with a peak of 8.3 GB.

The same seed gives the same raw output, bit for bit. The export step is repeatable on the CPU and not on CUDA; see [Reproducibility](../../using/reproducibility#the-export-step).

## Trellis2Pipeline

[[autodoc]] Trellis2Pipeline
    - all
    - __call__
    - remove_background
    - encode_image
    - sample_structure
    - sample_shape
    - decode_shape
    - sample_texture
    - decode_texture

## Trellis2Output

[[autodoc]] pipelines.trellis2.pipeline_trellis2.Trellis2Output

## Trellis2MeshProcessor

[[autodoc]] Trellis2MeshProcessor

Its `postprocess` is [`DualGridMeshProcessor.postprocess`].
