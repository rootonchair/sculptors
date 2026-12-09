# sculptors

One diffusers-style API for open 3D generation models, from `from_pretrained` to an exported mesh.
None of the models needs a compiled extension of its original repo: every sparse op and almost every mesh op has a pure PyTorch / NumPy / SciPy implementation. The exception is mesh simplification, done by `pyfqmr`, a base dependency with prebuilt wheels.
The ported models load their image encoder through `transformers` (an extra).

This is version 0.1: the library foundation and four ported generators: TripoSG, TRELLIS.2, Pixal3D and the text-to-3D model of the first TRELLIS, plus BiRefNet for background removal.
The spec's working name was Forma; the code uses the name it chose, `sculptors`.

Documentation: [`docs/source/en`](docs/source/en/index.md). Start with the [quickstart](docs/source/en/quicktour.md); there are guides for each task, conceptual pages on the design and on how models are verified, and an API reference generated from the docstrings.

## Status

| Area | In 0.1 | Not yet |
| --- | --- | --- |
| Core types | `Mesh` (with an optional `Material`), `Gaussians` (3D Gaussian splats, PLY export), `SDFGrid`, `SparseTensor` | |
| Sparse backend | Reference backend: submanifold and strided conv, down/up-sampling, reference-guided subdivide, full / windowed / serialized self-attention, cross-attention; backend registry and `set_backend` | Accelerated backends (spconv, FlexGEMM, fVDB, flash-attention) |
| Geometry | Surface nets on dense and sparse SDFs, near-surface sampling of point-query fields (`sample_field`), Marching Cubes via scikit-image, mesh → SDF with flood-fill watertighting, QEM decimation, hole filling, UV unwrap, lathe rebuild, LOD chain | Dual contouring with normals, quad remeshers |
| Raster | Tile-based rasterizer, UV-space texture baking with seam dilation | Camera rendering, projection of a reference image |
| Loading | `Pipeline.from_pretrained` with `sculptors_index.json`, per-pipeline component loading, shared components, components from `transformers` / `diffusers` (`[library, class]` index entries), `ModelMixin` with `subfolder` / `dtype` / `variant`, one `ConfigMixin` under models, schedulers and processors (`model.config`), `enable_model_cpu_offload`, components loaded from another repo (a third index item), conversion scripts for the original checkpoints in `scripts/`, converted weights on the Hub (public for TripoSG, TRELLIS.2, Pixal3D, TRELLIS-text and IDOL; private for the models with non-commercial or regional licences) | LoRA |
| Pipelines | **`TripoSGPipeline`** (image → mesh), **`Trellis2Pipeline`** and **`Pixal3DPipeline`** (image → mesh with PBR textures), **`TrellisTextTo3DPipeline`** (text → mesh with a base-colour texture), all from the original weights; **`TriFlowPipeline`** (mesh → retopologized triangles); `sculptors.pipeline(task)`; mesh post-processing on the processors (`MeshProcessor.postprocess`, `Trellis2MeshProcessor.postprocess`); one call contract per task, checked by a contract test | Ports of Direct3D-S2, Hunyuan3D 2.1 (see `TODO.md`) |
| Around it | Processors, flow-matching Euler and Heun schedulers, `sculptors.eval` metrics, `sculptors serve`, 203 tests plus 152 parity tests (`pytest -m parity`; they need fixtures made with each original repo, and are skipped without them) | Training examples, benchmark splits, render-based FID, quad-pairable ratio, ComfyUI pack |

## Models

| Model | Task | Licence (code and weights) | Weights | Checked against the original |
| --- | --- | --- | --- | --- |
| TripoSG | image → mesh | MIT | `sculptors-community/TripoSG`, converted from `VAST-AI/TripoSG` | Network, scheduler and preprocessing on 5 inputs (Apple GPU and CUDA, float32 and float16); mesh compared with the original extraction |
| BiRefNet | image → foreground mask (the `background_remover` component) | MIT | `ZhengPeng7/BiRefNet`, original weight file loaded as it is | Network and image-to-mask on 5 inputs, CPU and Apple GPU |
| TRELLIS.2 | image → mesh + PBR attributes on voxels, baked to a textured GLB | MIT; its DINOv3 encoder is gated with its own licence | `sculptors-community/TRELLIS.2-4B`, converted from `microsoft/TRELLIS.2-4B` | All three stages on 5 inputs: structure on an Apple GPU, shape and texture on CUDA, in float32 and in the released half-precision mix |
| Pixal3D | image → mesh + PBR attributes on voxels, aligned with the image | MIT; DINOv3 as above; the NAF upsampler is Apache-2.0 | `sculptors-community/Pixal3D`, converted from `TencentARC/Pixal3D` (single-view files) | Conditioning, the four flow models and their samplings on 5 inputs, on CUDA in float32 and in the released half-precision mix. Decoders are TRELLIS.2's files |
| TRELLIS (text) | text → mesh with vertex colours, baked to a textured GLB | MIT; FlexiCubes extraction is Apache-2.0; CLIP text encoder MIT | `sculptors-community/TRELLIS-text-xlarge`, converted from `microsoft/TRELLIS-text-xlarge` | Text tokens, both flow models and their samplings, the mesh decoder and the mesh extraction on 3 prompts, on CUDA in float32 and in the released half precision. Not ported: the Gaussian and radiance-field decoders and the original's texture bake |
| Hunyuan3D 2.1 (shape) | image → mesh | Tencent Hunyuan 3D 2.1 community licence (not in the EU, UK and South Korea) | `sculptors-community/Hunyuan3D-2.1`, converted from `tencent/Hunyuan3D-2.1` | Every stage on 5 inputs on CUDA in the released float16, from the preprocessed image (exact with OpenCV) to the occupancy field: equal to the bit. Meshes from the library's extraction lie on the original's surface |
| Hunyuan3D 2.0, 2mini, 2mv (shape; fast and turbo variants) | image (2mv: several views) → mesh | Tencent Hunyuan 3D 2.0 community licence (not in the EU, UK and South Korea) | `sculptors-community/Hunyuan3D-2`, `-2-Fast`, `-2-Turbo`, `-2mini`, `-2mini-Fast`, `-2mini-Turbo`, `-2mv`, `-2mv-Fast`, `-2mv-Turbo`, converted from `tencent/Hunyuan3D-2`, `-2mini` and `-2mv` | 2mini, 2mini-turbo with its turbo VAE, and 2mv-fast on 2 inputs each on CUDA in float16, from the preprocessed images through the whole sampling to the field: equal to the bit. FlashVDM's adaptive token selection not ported |
| IDOL | image → 3D Gaussians (task `image-to-3dgs`) | Apache-2.0; its DINOv3 encoder is gated with its own licence; the FLUX.2 VAE is taken from FLUX.2-klein (Apache-2.0), equal to FLUX.2-dev's in bfloat16 | `sculptors-community/IDOL`, converted from `speridlabs/idol` | Every stage on 5 inputs on CUDA, from the preprocessed image to the Gaussians, equal to the bit to the original's eager model, random draws included (a CUDA generator is the original's seed). The original compiles its transformer on CUDA, which moves its final latents by 1.6%. BiRefNet masks in float16: 0.2% of pixels differ |
| TriFlow | mesh → mesh with artist-like triangle topology | ADPNCL v1.0 (non-commercial), code and weights; its networks build on Direct3D-S2 and TRELLIS (MIT) | `sculptors-community/TriFlow`, converted from `lihcxr/TriFlow` | Every stage on 5 inputs against the original on CUDA, float32 and fp16, without MeshLib: voxels equal to Open3D's, SDF encoder 4e-4, flow model and its 50-step sampling to 5e-5, decoder per voxel, final meshes on the same surface (within 0.02 voxel on average) with face counts within 0.6%. Preprocessing is sculptors' own (the original's uses MeshLib) |

The weights are the original authors' files, arranged as sculptors pipeline folders in the `sculptors-community` organisation on the Hub. Those repositories are private for now: without access, convert the originals with the scripts in `scripts/` (`python scripts/convert_triposg_to_sculptors.py --output ./TripoSG`) and load the folder. Nothing is converted at load time.

A model counts as supported only with a parity test against its reference repo. `sculptors.testing` holds dummy pipelines with random weights (SparseFlow) for the tests; they are not models.

## Install

```bash
pip install -e .            # torch, numpy, scipy, pillow, huggingface_hub, safetensors, pyfqmr
pip install -e ".[mesh]"    # + xatlas, trimesh, scikit-image
pip install -e ".[fast]"    # + meshoptimizer (see the note below)
pip install -e ".[transformers]"   # the image encoders of TripoSG (DINOv2), TRELLIS.2 and Pixal3D (DINOv3)
sculptors env               # versions, accelerator, optional packages found
```

`pyfqmr` simplifies meshes and is the one compiled dependency of the base install; it ships wheels for Linux, macOS and Windows. Without the extras, UV unwrapping uses the built-in projection charts. TRELLIS.2 and Pixal3D also need `".[transformers]"` for their image encoder.

## TripoSG: image to mesh

```python
import PIL.Image, torch, sculptors as sc

pipe  = sc.Pipeline.from_pretrained("sculptors-community/TripoSG").to("cuda")     # downloads 8 GB once
image = PIL.Image.open("object.png")                                   # RGBA cut-out; its alpha is the object mask
mesh  = pipe(image=image, generator=torch.Generator("cpu").manual_seed(0)).meshes[0]
sc.export_to_glb(mesh, "object.glb")
```

`resolution` sets the lattice the shape is sampled on (512 by default, 256 for a quick preview). `examples/triposg_image_to_mesh.py` is a command-line version.

For an image without an alpha channel, give the pipeline a background remover. BiRefNet is ported (0.4 GB, MIT); the original TripoSG uses RMBG-1.4, whose licence is non-commercial.

```python
pipe.background_remover = sc.BiRefNet.from_pretrained("ZhengPeng7/BiRefNet").to("cuda")
mesh = pipe(image=PIL.Image.open("photo.jpg")).meshes[0]

mask = pipe.background_remover.predict_masks([sc.ImageProcessor.to_tensor(image)[0]])[0]   # or on its own: (H, W) in [0, 1]
```

The BiRefNet port loads the original weight file without the repo's remote code and matches the original network to 1e-5 relative (2e-6 typical on CPU), with every mask pixel equal, on 5 images; masks computed from the image file agree with the original usage example at over 99.5% IoU.

What the parity tests show (`pytest -m parity`; fixtures come from `tests/parity/make_triposg_fixtures.py` run with the original code, and `tests/parity/report_triposg.py` prints the numbers), on 5 inputs:

| Stage | Apple GPU, float32, 10 steps | CUDA, float32, 50 steps | CUDA, float16, 50 steps |
| --- | --- | --- | --- |
| Preprocessing (crop, pad, resize, normalise) | identical pixels | identical | identical |
| DINOv2 image tokens | 3e-6 relative | identical | identical |
| One transformer call | 8e-7 | 0.4% | identical |
| VAE field at 20,000 points | 4e-6, every sign equal | 0.8–1.2%, 99.9% of signs equal | identical |
| Latents after 3 sampling steps, from the image and stored noise | under 1e-4 | 4e-4 | 3e-4 |
| Shape after all sampling steps: points with the same inside/outside | over 98% | 99.7–99.9% | 99.7–100% |

CUDA is an RTX PRO 6000 (Blackwell) with torch 2.7. The float32 column there is the original's own noise, not a porting difference: on that GPU two float32 calls of the original transformer on the same input differ from each other by 0.4%, and in float64 this port and the original agree exactly (difference 0.0). In float16 single calls are bit-identical.

Sampling amplifies rounding: changing the starting noise by one part in a million moves the final latents by several percent, and after 50 steps the latents differ from the original's by 10–20%. So the end of the loop is compared by the decoded shape, not value by value.

**The mesh.** Surface extraction is the library's own (near-surface sampling plus surface nets), compared here with the original's (`diso` dual marching cubes) from the same latents, at resolution 512:

- The original places its vertices with a divisor of 512 on a lattice of 504 cells, so its meshes are 1.6% smaller than the field they come from, shrunk towards one corner of the cube. This library does not reproduce that. With the original's vertices rescaled by 512/504, the two surfaces are 0.0023–0.0027 apart on average (the cube is 2 wide, a cell is 0.004), which is the resolution of the measurement itself.
- On 3 of the 5 inputs the surfaces coincide everywhere. On the other 2, this library's mesh has 8% and 35% more surface: thin sheets where the field barely crosses zero. The original network's field does change sign there; the original extraction does not follow them and leaves 4,000–5,000 open edges where it stops. Those two inputs are crude cut-outs with leftover background, which is probably what the sheets are.
- Open edges: 0 on all 5 here, 100–4,800 in the original's meshes. Non-manifold edges (where surfaces touch, inherent to surface nets): 0.08–0.36% of edges here, almost none in the original's.

Not checked: `vae.encode` against the original (it uses its own farthest-point sampling).

Speed, 2048 tokens, guidance on:

| | Per sampling step | Extraction at 512 | Peak memory |
| --- | --- | --- | --- |
| RTX PRO 6000, float16 | 0.16 s | 0.5 s at 256, 1.1 s at 512, 4.3 s at 1024 | 5.4 GB at 256, 6.0 GB at 512, 12.4 GB at 1024 |
| RTX PRO 6000, float32 | 1.4 s | 18–33 s at 512, measured before the surface sampling fix of 2026-12-04 | 8.4 GB, likewise |
| Apple M-series laptop (24 GB), float32 | 7 s | 180 s (100 s at 256) | |

On CUDA the lattice is built and queried on the GPU; it gives the same mesh as the CPU path (vertices within 1e-6). Elsewhere it is built on the CPU.

## TRELLIS.2: image to mesh with PBR voxels

```python
pipe = sc.Pipeline.from_pretrained("sculptors-community/TRELLIS.2-4B")   # 14 GB, plus DINOv3 from its own gated repository
pipe.enable_model_cpu_offload("cuda")                                        # one model on the GPU at a time: 3–9 GB
mesh = pipe(image=PIL.Image.open("object.png"), generator=torch.Generator("cpu").manual_seed(0)).meshes[0]
sc.export_to_glb(mesh, "object.glb")                     # up to 1M faces, 4096 PBR textures, y up, inside [-1, 1]^3
```

The call returns the finished mesh: the decoders' raw output goes through the export step described below, which adds 40–50 s. To export one generation several times, or to work on the raw output, ask for it:

```python
out  = pipe(image=image, generator=g, output_type="raw")
raw  = out.raw_meshes[0]                                 # geometry in [-0.5, 0.5]^3, several million faces at 1024
coords, attrs = out.voxel_coords[0], out.voxel_attrs[0]  # base colour, metallic, roughness, alpha on a 1024^3 grid
mesh = pipe.mesh_processor.postprocess(raw, coords, attrs, out.resolutions[0], face_count=50_000, texture_size=4096, device="cuda")
```

`num_inference_steps` and `guidance_scale` take one number or a dict naming the samplings (`structure`, `shape`, `shape_hr`, `texture`); by default each runs 12 steps with guidance 7.5 and the texture sampling unguided, as in the original. A list of images is generated one after another.

`pipeline_type` is `"1024_cascade"` (default), `"512"`, `"1536_cascade"` or `"1024"`, the original's four types. `"1024"` samples once with the 1024 models on a 64³ structure; it ran on one photo (65 s, 15 GB peak) and was not compared with the original, though each model it uses was.

Three flow-matching stages on voxels, as in the original: occupied voxels, then a shape latent decoded to a mesh (512, then 1024 on the voxels the 512 result points at), then a texture latent decoded to PBR attributes on the surface voxels. The image encoder is DINOv3, a gated repo: your Hugging Face account needs access to `facebook/dinov3-vitl16-pretrain-lvd1689m`.

Against the original (`tests/parity/make_trellis2_fixtures.py`, `report_trellis2.py`), on 5 inputs, float32:

| Stage | Result |
| --- | --- |
| Preprocessing | identical pixels |
| Structure: image → occupied voxels (Apple GPU) | one flow call 2e-6, decoder 8e-7, the same voxels after the full sampling |
| One call of a shape or texture flow model (CUDA) | 0.6–1.4% from the original, and the same call repeated differs from itself by as much |
| Voxels chosen for the 1024 sampling, from the same 512 latent | equal but for 0–2 voxels in 0.5–1.7 million |
| Shape decoder, from the same latent | values within 0.1–0.3%, the same edge flags, the same voxels but for 1–11 in 2–7 million |
| Mesh | vertices 3e-7 to 4e-6 voxels apart on average, face counts within 16 of 3–13 million |
| Texture latent after the full sampling | 0.4–0.7% |
| PBR voxels, from the same latent | 1e-4 mean difference, which is the half-precision storage of the fixtures |
| Whole cascade from the 512 noise | 98–99% of the 1024 voxels in common |

The original's sparse convolution kernels (FlexGEMM, Triton) did not compile on the test machine (RTX PRO 6000, torch 2.7), so the reference ran FlexGEMM's plain PyTorch algorithm, in blocks of rows to fit in memory. The sparse convolution here is the library's own and needs no extension.

The one-call pipeline was run on two of the inputs on CUDA: 100–170 s each in float32, 6–12 GB peak with offloading, 3.4 and 9.9 million faces. The mesh is the decoder's raw dual grid: on the smaller one 8% of its edges are open and 3% non-manifold, in 1,451 components. The original repairs that at export (hole filling, then remeshing); here `postprocess` does, see below.

`dtype="auto"` is the precision the weights were released for: the blocks of the flow models in bfloat16 and of the decoders in float16, with the layers around them in float32, as in the original. It is the default. `dtype=torch.float32` runs everything in float32, which is what a CPU needs. On the test GPU the released mix is deterministic and 2–3 times faster end to end (37–60 s per shape against 100–170 s, peak 3–9 GB), and it is checked against the original run the same way, on the same 5 inputs:

| Stage, released precision (CUDA) | Result |
| --- | --- |
| Structure stage: one flow call, and the latent after the first sampling steps from the same noise | within 1e-6 relative; over 99.9% of occupied voxels shared |
| One call of a shape or texture flow model | identical, bit for bit |
| The three samplings, 12 steps each, from the same noise | identical, bit for bit |
| Whole cascade from the 512 noise | the same 1024 voxels in 4 cases, one voxel of 18,730 apart in the fifth |
| Shape decoder (float16), from the same latent | values 4–9% apart, 99.5–99.9% of edge flags and voxels equal |
| Mesh | vertices 0.001–0.003 voxels apart on average, face counts within 0.01% |
| PBR voxels, from the same latent | 2e-4 mean difference |

The decoder difference is float16 rounding, not a porting difference: this library's float32 decoder is as far from the original's float16 output (6%) as its own float16 decoder is. The two sum the 27 taps of a convolution in a different order. For the reference run the original's attention calls went through PyTorch's `scaled_dot_product_attention`, because xformers has no half-precision kernel for that GPU.

Bit-for-bit agreement needs the arithmetic around the models in the original's order too (the timestep embedding's frequencies and the structure model's rotary phases computed on the CPU, the schedule in float64, the guidance rescaling): half-precision blocks turn a last-bit difference of their input into a 1% difference of their output.

### Export

`Trellis2MeshProcessor.postprocess`, the post-processing of the pipeline's `mesh_processor`, turns the raw mesh and the voxels into a textured `Mesh`, in five steps. `pipe(...)` runs it by default; with `output_type="raw"` you call it yourself:

1. **Rebuild.** The raw mesh has open and non-manifold edges (5% each on the test shapes) that stop every edge-collapse simplifier far above its target. It is rebuilt as a closed surface on a 512³ grid (`geom.watertight`); thin sheets come out as thin solids, about one grid cell thicker. `remesh=None` skips this and simplification falls back to vertex clustering, which breaks thin stems up.
2. **Simplify** to `face_count` (1,000,000 by default, the target of the original's export) and drop floating specks.
3. **Pull back**, only when asked: `project=0.5` moves the vertices half of the way back to the raw surface, which takes back most of the thickening. The original's export does not, so the default is 0.
4. **Unwrap.** Above 50,000 faces `geom.uv_unwrap` uses its `"box"` method: connected faces that look along the same axis form a chart, projected along that axis; faces hidden behind others of the same axis (a shoulder under hair) go to separate charts. It takes seconds at any size. xatlas gives fewer seams and is the default below 50,000 faces when installed, but it did not finish in 100 minutes on a 1.5-million-face mesh.
5. **Bake** base colour, metallic and roughness from the voxels. Each texel is read at the closest point of the raw mesh, trilinearly over the voxels that exist, as the original does.

The result is turned y up, as the original's export does, and scaled by two into [-1, 1]^3, the cube every finished mesh of this library lives in (`common_frame=False` keeps the model's frame).

Against the original's export (`o_voxel.postprocess.to_glb`, with its CuMesh and nvdiffrast extensions, which do run on this GPU), on a bust generated with both the `"1024_cascade"` and `"1024"` types:

| Check | Result |
| --- | --- |
| Reading the voxels at 200,000 points of the raw surface | within 5e-7 of the original's `grid_sample_3d` |
| This library's baking on the original's exported mesh and UVs, against the original's texture | 0.003 mean difference; 0.01% of 2 million texels differ by more than 0.1 |
| Whole export, same face budget and texture size | no visible difference in four views; 48 s here, 31–42 s for the original |

The meshes themselves differ (another rebuild, another simplifier, another unwrap), so the last row is a comparison by eye.

On the RTX PRO 6000 the export at the default settings, the original's 1,000,000 faces and 4096 px textures, takes 52–55 s on two shapes of 12 and 15 million raw faces (47–48 s at 200,000 faces and 2048 px). Two more shapes were exported and checked by eye before the last two fixes, a crown (14.7M raw faces) and a plant with thin stems (2.6M).

From a photo without an alpha channel, give the pipeline a background remover first (`pipe.background_remover = sc.BiRefNet.from_pretrained("ZhengPeng7/BiRefNet")`, before `enable_model_cpu_offload`); it runs once per call. `examples/trellis2_image_to_glb.py photo.jpg out.glb` does all of it: on a 400-pixel photo of a bust on a grey background it took 67 s to generate (18.9M raw faces, including loading) and 48 s to export on the same GPU.

The box unwrap cuts intricate shapes into many charts (about 30,000 on both test shapes, filling a third of the atlas), so use `texture_size=4096` for close-ups. Simplification at this size is done by `pyfqmr` (or meshoptimizer or `fast-simplification` when installed). If none can be imported, `geom.decimate` warns and falls back to vertex clustering, which tears holes into the mesh.

## Pixal3D: image to mesh aligned with the image

```python
import math

pipe = sc.Pipeline.from_pretrained("sculptors-community/Pixal3D")   # 22 GB, plus DINOv3 from its own gated repository
pipe.enable_model_cpu_offload("cuda")
mesh = pipe(image=PIL.Image.open("cutout.png"), fov=math.radians(40), generator=torch.Generator("cpu").manual_seed(0)).meshes[0]
sc.export_to_glb(mesh, "out.glb")
```

Pixal3D is TRELLIS.2 with one change: every voxel token also receives the image features found where the voxel lands in the picture, for a pinhole camera in front of the object. The decoders are the same files, and the call takes the same arguments and returns the same output as TRELLIS.2's (see above). `examples/pixal3d_image_to_glb.py` is the photo → GLB script.

- **`fov`** is the horizontal field of view of the camera that took the picture, in radians. The original estimates it from the image with MoGe-2, which is not ported: without `fov` the original's default of 49° is assumed.
- **`pipeline_type`** is `"1536_cascade"` (default, as in the original) or `"1024_cascade"`.
- **No compiled extension.** The original upsamples the image features with NAF through the NATTEN extension; here that attention is plain PyTorch and is evaluated only at the pixels the voxels project to.
- **Not ported:** the multi-view weights and pipeline.

Measured against the original on an RTX PRO 6000, on 5 images, each step fed with the original's output of the step before:

| Step | Released precision (`dtype="auto"`) | float32 |
| --- | --- | --- |
| Preprocessed image, image tokens, structure-stage projection | equal | equal |
| NAF upsampling and the projected features of the later stages | within 4e-7 | within 4e-7 |
| One call of each of the four flow models | equal | 0.6–2.6% |
| Latents after each full sampling; structure voxels | equal; identical | 0.3–18%; 95–99% overlap |

The float32 differences are the size of that GPU's own run-to-run differences in float32, as for TRELLIS.2.

## TRELLIS: text to mesh

```python
pipe = sc.Pipeline.from_pretrained("sculptors-community/TRELLIS-text-xlarge").to("cuda")   # 5 GB
mesh = pipe(prompt="a chair looking like an avocado", generator=torch.Generator("cpu").manual_seed(1)).meshes[0]
sc.export_to_glb(mesh, "chair.glb")
```

The text-conditioned model of the first TRELLIS, and the library's `text-to-3d` pipeline. Two samplings on voxels (structure, then a structured latent), a decoder to FlexiCubes features on a 256^3 grid, and a mesh with a colour per vertex extracted from them. `examples/trellis_text_to_glb.py` is the prompt → GLB script.

- **`guidance_scale`** means what it means elsewhere in the library, 1 being no guidance: the original's `cfg_strength` of 7.5 is 8.5 here. `num_inference_steps`, `guidance_scale` and `latents` take a dict naming the stages `"structure"` and `"latent"`.
- **`output_type="raw"`** returns the extracted mesh, a few hundred thousand triangles with `vertex_attrs["color"]`; `pipe.mesh_processor.postprocess(raw, face_count=..., texture_size=...)` simplifies it, unwraps it and bakes the colours into a texture.
- **Not ported:** the Gaussian and radiance-field decoders, and the original's texture bake, which renders the Gaussians (its rasteriser is non-commercial). The texture here has the detail of the 256 grid and is blurrier than the original's. The export also does not remove faces hidden inside the shape, as the original's does.

## Post-process any mesh

```python
import sculptors as sc

mesh = sc.load_mesh("scan.stl")
print(sc.geom.topology_report(mesh))             # open or non-manifold edges stop a collapse short of its budget
low = sc.geom.decimate(sc.geom.watertight(mesh), face_count=6000)   # rebuild closed, then collapse edges
sc.export_to_glb(low, "scan_low.glb")
```

Nothing is repaired unless you ask: leave `watertight` out to keep the surface as it is. `face_count` is a target; `hard_budget=True` guarantees it. `sc.SDFMeshProcessor().postprocess(mesh, face_count=6000, remesh=True, return_reports=True)` does the same in one call, keeps scale and position, and reports on the result. The mesh processors of the models (`pipe.mesh_processor`) each reduce faces their own way; their base class, `MeshProcessor`, is only an interface.

## Pipelines and tasks

Every pipeline belongs to a task, and a task fixes the inputs, the result and the names of the arguments. As in diffusers, each pipeline writes its own `__call__`; `tests/test_pipeline_contract.py` checks every pipeline class against its task.

| Task | Class | Call | Result |
| --- | --- | --- | --- |
| `image-to-3d` | `ImageTo3DPipeline` | `pipe(image, *, output_type="mesh", face_count=None, return_dict=True, ...)` | `.meshes`: finished, export-ready meshes |
| `mesh-to-mesh` | `MeshToMeshPipeline` | `pipe(mesh, *, face_count=None, return_dict=True, ...)` | `.meshes` at the input's scale and position, `.reports` |
| `mesh-texturing` | `MeshTexturingPipeline` | `pipe(mesh, image, *, output_type="mesh", texture_size=..., return_dict=True, ...)` | `.meshes`: the same geometry with a material |

```python
import torch, sculptors as sc

pipe = sc.Pipeline.from_pretrained("sculptors-community/TripoSG").to("cuda")   # class read from sculptors_index.json
mesh = pipe(image=image, generator=torch.Generator("cpu").manual_seed(0)).meshes[0]
sc.export_to_glb(mesh, "chair.glb")                      # the same two lines for every image-to-3d pipeline

low  = pipe(image=image, face_count=4000).meshes[0]                  # a face budget, on every image-to-3d pipeline
low  = pipe.mesh_processor.postprocess(mesh, face_count=4000)         # or afterwards, on any mesh
```

`Mesh` is the only result type: a textured result is a mesh with a `material`, and `sc.export_to_glb` writes it. A finished mesh is in the cube [-1, 1]^3 with y up.

Only the task's arguments are common to all its pipelines. The rest come in groups that a pipeline has whole or not at all, under the same names everywhere:

| Group | Arguments | Which pipelines |
| --- | --- | --- |
| Task core | `image`, `output_type`, `face_count`, `return_dict` | Every image-to-3d pipeline |
| Denoising loop | `num_inference_steps`, `guidance_scale`, `generator`, `latents`, `callback_on_step_end` | Flow and diffusion models: TripoSG, TRELLIS.2, Pixal3D |
| Texture | `texture`, `texture_size` | Models with a texture stage: TRELLIS.2, Pixal3D |
| Model-specific | `resolution`, `num_tokens` (TripoSG); `pipeline_type` (TRELLIS.2); `fov` (Pixal3D) | |

- **No `seed`:** `generator` is the only source of randomness; a list gives one per image.
- **Stages:** `pipe.stages` names a pipeline's samplings. `num_inference_steps`, `guidance_scale` and `latents` take one value or a dict naming stages; the callback is `fn(pipe, stage, step, timestep, {"latents"})`.
- **`output_type`:** `"mesh"` is the finished result. `"latent"` stops before decoding. A model may add an intermediate of its own, listed in `pipe.output_types`: `"sdf"` for TripoSG, `"raw"` for TRELLIS.2 and Pixal3D. The field read is `.meshes`, `.latents`, `.sdfs` or `.raw_meshes` accordingly; a field that was not asked for is `None`.
- **Absent, not ignored:** an argument a pipeline has no use for is not in its signature. A feed-forward model would have the task core only.

Models with weights are pipeline components, as in diffusers: the image encoder (`image_encoder`, e.g. a DINO model loaded from `transformers`) and the optional background remover (`background_remover`, anything with `predict_masks`). The processor holds no weights. The remover runs only on images without an alpha channel.

To try the API without weights, `examples/sparseflow_random_weights.py` builds a tiny random pipeline repo from `sculptors.testing` and chains the three tasks.

## Processors, one-liner, server

```python
proc   = sc.AutoProcessor.from_pretrained(repo)
inputs = proc(images=image, return_tensors="pt")             # crop to the mask, resize, normalize; masks= takes your own

inputs = sc.SDFMeshProcessor(resolution=256)(meshes=mesh)    # watertight, unit cube, sparse SDF band
inputs.sdf, inputs.transform                                  # SparseTensor; transform.undo(mesh) maps results back

mesh   = sc.pipeline("image-to-3d", "sculptors-community/TripoSG")("cutout.png")   # an alpha channel in the file is kept as the mask
```

```bash
sculptors serve path/or/repo --port 8000
```

`POST /v1/generate` takes `{"inputs": {"image" | "mesh": <base64>}, "parameters": {...}, "seed": 0, "output_format": "glb"}` for every pipeline and returns its `.meshes`; `GET /v1/pipeline` lists what the loaded pipeline accepts. The server has no per-model code: it reads the pipeline's signature. It was tested with the dummy pipelines and the retopology pipeline, not with the generators. Files travel inline; the server does not read paths or fetch URLs from requests.

## Logging

As in diffusers: a progress bar per sampling, labelled with its stage, a bar while a pipeline loads, and one library logger. Warnings are shown by default; `sc.logging.set_verbosity_info()` (or `SCULPTORS_VERBOSITY=info`) adds what each stage found and the steps of the export with their timings. For a server, `sc.logging.set_verbosity_error()` and `sc.logging.disable_progress_bar()` silence it; `pipe.set_progress_bar_config(disable=True)` hides one pipeline's bars.

## Sparse backend

```python
from sculptors.sparse import SparseTensor, SparseConv3d

x = SparseTensor(coords, feats, resolution=256)     # coords int32 (N, 4) = [batch, x, y, z]
y = SparseConv3d(64, 64)(x)                          # neighbour maps cached on the coords
sc.set_backend("reference")                          # force the pure-PyTorch ops
```

Sparse conv and attention are tested against dense `Conv3d` and SDPA to 1e-5. `examples/benchmark_sparse.py` times the ops; on an Apple M-series laptop with 200k voxels and 64 channels a cached submanifold conv takes about 420 ms on CPU and 200 ms on MPS. The spec's latency target is defined against each model's CUDA stack and has not been measured.

## Adding a model

TripoSG is the worked example. Model classes with a config (`ModelMixin`, `@register_to_config`) that return output objects, a conversion script in `scripts/`, a pipeline folder under `src/sculptors/pipelines/` whose pipeline subclasses its task class and passes `tests/test_pipeline_contract.py`, a processor, a parity test on 5 fixed inputs with stored initial noise, and a model card with the converted weights.

## Tests

```bash
pip install -e ".[dev]" && pytest
```

## Notes on the spec

- `meshoptimizer` is published on PyPI as a source distribution only, so installing it compiles C++ locally. It is therefore an optional extra here, not a default dependency as the spec assumed.
- The index file is `sculptors_index.json` (the spec's `forma_index.json`).
- `load_image` converts to RGB as specified, which drops alpha. To use an existing alpha channel as the foreground mask, pass the RGBA PIL image directly.
- `sculptors.pipeline("image-to-3d")` opens files keeping their alpha channel. For an image without one, give the pipeline a `background_remover` (see above); without either the whole image is treated as the object, with a warning.
- No license file yet: that waits on the spec's open question about who owns the project.
