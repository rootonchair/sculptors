# TRELLIS.2

TRELLIS.2 generates a mesh with PBR textures from one image. It was released by Microsoft at [microsoft/TRELLIS.2](https://github.com/microsoft/TRELLIS.2) under the MIT licence.

Three flow-matching stages run on voxels, as in the original:

1. **Structure:** which voxels of a coarse grid are occupied.
2. **Shape:** a latent on those voxels, decoded to a mesh. The cascade types sample at 512, then again at 1024 or 1536 on the voxels the first result points at.
3. **Texture:** a latent on the same voxels, conditioned on the shape latent, decoded to base colour, metallic and roughness on the surface voxels.

An export step then turns the decoders' raw output into a finished mesh.

| | |
|---|---|
| Task | `image-to-3d` |
| Weights | [microsoft/TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B), 15 GB, converted on first load |
| Image encoder | DINOv3 (`facebook/dinov3-vitl16-pretrain-lvd1689m`), a gated repository: accept its licence first |
| Components | `processor` ([`Trellis2ImageProcessor`]), `image_encoder`, `structure_flow`, `shape_flow_512`, `shape_flow_1024`, `texture_flow_512`, `texture_flow_1024` ([`Trellis2FlowTransformer`]), `structure_decoder` ([`Trellis2StructureDecoder`]), `shape_decoder`, `texture_decoder` ([`Trellis2SparseDecoder`]), `sampler`, optional `background_remover` |
| Stages | `structure`, `shape`, `shape_hr` (cascade types only), `texture`: 12 steps each; guidance 7.5, texture unguided |
| `output_type` | `"mesh"`, `"raw"`, `"latent"` |
| Result frame | y up, inside [-1, 1]^3 |

## Usage

```python
import PIL.Image, torch
import sculptors as sc

pipe = sc.Pipeline.from_pretrained("microsoft/TRELLIS.2-4B", dtype="auto")
pipe.enable_model_cpu_offload("cuda")
mesh = pipe(image=PIL.Image.open("object.png"), generator=torch.Generator("cpu").manual_seed(0)).meshes[0]
sc.export_to_glb(mesh, "object.glb")                      # 200,000 faces, 2048 px PBR textures
```

`examples/trellis2_image_to_glb.py` is a command-line version that also removes the background of a photo.

## Pipeline types

`pipeline_type` selects one of the original's four configurations.

| `pipeline_type` | Samplings | Notes |
|---|---|---|
| `"1024_cascade"` (default) | structure, shape at 512, shape at 1024, texture | the original's default |
| `"1536_cascade"` | the same, second shape sampling at up to 1536 | drops in steps of 128 when the voxels exceed `max_num_tokens` |
| `"512"` | structure, shape at 512, texture | fastest |
| `"1024"` | structure on a 64^3 grid, shape at 1024, texture | ran on one photo; not compared with the original as a whole |

## Precision

`dtype="auto"` loads the precision the weights were released for: the blocks of the flow models in bfloat16 and of the decoders in float16, with the layers around them in float32. It is two to three times faster than float32 and is the configuration in which the flow models match the original bit for bit.

## The raw output and the export step

The default call returns the finished mesh, which adds the export time to the call. `output_type="raw"` stops before it, so that one generation can be exported several times.

```python
out = pipe(image=image, generator=g, output_type="raw")
raw = out.raw_meshes[0]                                   # [-0.5, 0.5]^3, z up, millions of faces
coords, attrs = out.voxel_coords[0], out.voxel_attrs[0]   # PBR attributes on a 1024^3 grid
mesh = out.postprocess(face_count=50_000, texture_size=4096, device="cuda")
```

[`~pipelines.trellis2.pipeline_trellis2.Trellis2Output.postprocess`] does five things:

1. **Rebuild.** The raw mesh has open and non-manifold edges that stop every edge-collapse simplifier. It is rebuilt as a closed surface on a 512^3 grid; thin sheets come out about one grid cell thicker.
2. **Simplify** to `face_count` and drop floating specks.
3. **Pull back.** The vertices move half of the way back to the raw surface.
4. **Unwrap.** Above 50,000 faces a box projection is used: it takes seconds at any size but cuts intricate shapes into many charts, so use `texture_size=4096` for close-ups.
5. **Bake** base colour, metallic and roughness from the voxels, each texel read at the closest point of the raw mesh.

## Sampling one stage at a time

The stage methods are public. They take the original's sampling settings (`guidance_rescale`, `guidance_interval`, `shift`) that `__call__` does not expose.

```python
cond = pipe.encode_image(image, 512)
coords, _ = pipe.sample_structure(cond, 32, generator=g)
slat, resolution = pipe.sample_shape(cond, coords, generator=g)
mesh, subs, _ = pipe.decode_shape(slat, resolution)
```

## Measurements

Compared with the original on five inputs on an RTX PRO 6000.

| Check | Released precision | float32 |
|---|---|---|
| One call of a shape or texture flow model | identical, bit for bit | 0.6–1.4%, the size of the GPU's own run-to-run differences |
| The three samplings, 12 steps each, from the same noise | identical, bit for bit | texture latent within 0.4–0.7% |
| Shape decoder, from the same latent | values 4–9% apart (float16 rounding), 99.5–99.9% of voxels equal | values within 0.1–0.3% |
| Generation time per shape | 37–60 s | 100–170 s |
| Peak memory with offloading | 3–9 GB | 6–12 GB |

The export of a 19–22 million face bust to 200,000 faces takes 48 s, against 31–42 s for the original's export with its CUDA extensions. The exported meshes differ in triangulation and UV layout; they were compared by eye.

The original's sparse convolution extension did not compile on the test machine, so the reference ran its plain PyTorch path. The sparse convolution here is the library's own.

## Trellis2Pipeline

[[autodoc]] Trellis2Pipeline
    - all
    - __call__
    - encode_image
    - sample_structure
    - sample_shape
    - decode_shape
    - sample_texture
    - decode_texture

## Trellis2Output

[[autodoc]] pipelines.trellis2.pipeline_trellis2.Trellis2Output
    - postprocess

## Trellis2ImageProcessor

[[autodoc]] Trellis2ImageProcessor
