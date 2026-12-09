# TRELLIS

TRELLIS was proposed in [Structured 3D Latents for Scalable and Versatile 3D Generation](https://huggingface.co/papers/2412.01506) by Jianfeng Xiang, Zelong Lv, Sicheng Xu, Yu Deng, Ruicheng Wang, Bowen Zhang, Dong Chen, Xin Tong and Jiaolong Yang.

The abstract from the paper is:

*We introduce a novel 3D generation method for versatile and high-quality 3D asset creation. The cornerstone is a unified Structured LATent (SLAT) representation which allows decoding to different output formats, such as Radiance Fields, 3D Gaussians, and meshes. This is achieved by integrating a sparsely-populated 3D grid with dense multiview visual features extracted from a powerful vision foundation model, comprehensively capturing both structural (geometry) and textural (appearance) information while maintaining flexibility during decoding. We employ rectified flow transformers tailored for SLAT as our 3D generation models and train models with up to 2 billion parameters on a large 3D asset dataset of 500K diverse objects. Our model generates high-quality results with text or image conditions, significantly surpassing existing methods, including recent ones at similar scales. We showcase flexible output format selection and local 3D editing capabilities which were not offered by previous models. Code, model, and data will be released.*

The original code is at [microsoft/TRELLIS](https://github.com/microsoft/TRELLIS) and the text-conditioned weights at [microsoft/TRELLIS-text-xlarge](https://huggingface.co/microsoft/TRELLIS-text-xlarge), both under the MIT licence. The mesh extraction is [FlexiCubes](https://github.com/nv-tlabs/FlexiCubes), under the Apache-2.0 licence.

## Overview

[`TrellisTextTo3DPipeline`] generates a mesh with a base-colour texture from a prompt. It is the text-conditioned model of the first TRELLIS, and the only `text-to-3d` pipeline of the library.

Two flow-matching stages run on voxels, both conditioned on the CLIP tokens of the prompt. The structure stage finds the occupied voxels of a 64^3 grid. The latent stage generates a structured latent on them. A decoder turns the latent into FlexiCubes features on a 256^3 grid, from which a mesh with a colour per vertex is extracted.

| | |
|---|---|
| Task | `text-to-3d` |
| Components | `tokenizer` and `text_encoder` (CLIP ViT-L/14, from 🤗 Transformers), `structure_transformer` ([`TrellisStructureFlowTransformer`]), `structure_decoder` ([`Trellis2StructureDecoder`]), `latent_transformer` ([`TrellisLatentFlowTransformer`]), `mesh_decoder` ([`TrellisMeshDecoder`]), `scheduler` ([`FlowMatchEulerScheduler`]). The `mesh_processor` is a [`TrellisMeshProcessor`] |
| Stages | `structure`, `latent`: 25 steps each, guidance scale 8.5 between the noise levels 0.5 and 0.95 |
| `output_type` | `"mesh"`, `"raw"`, `"latent"` |
| Download | 5 GB, the CLIP text encoder included |
| Result | A mesh with 5% of the raw mesh's faces, as the original's export keeps, and a 1024 px base-colour texture, y up inside `[-1, 1]^3` |

> [!WARNING]
> This port covers the way from a prompt to a mesh. The original also decodes the latent to 3D Gaussians and to a radiance field, and bakes the texture of its exported mesh by rendering the Gaussians from a hundred views. Those decoders and that bake are not ported: the rasteriser they need has a non-commercial licence. The texture here is baked from the colours the mesh decoder predicts on the 256^3 grid, so it is blurrier than the original's.

## Usage

```py
import torch
import sculptors as sc

pipe = sc.Pipeline.from_pretrained("sculptors-community/TRELLIS-text-xlarge").to("cuda")

mesh = pipe(prompt="a chair looking like an avocado", generator=torch.Generator("cpu").manual_seed(1)).meshes[0]
sc.export_to_glb(mesh, "chair.glb")
```

A list of prompts gives one mesh per prompt, generated one after another.

### Guidance

`guidance_scale` follows the convention of the rest of the library, where 1 means no guidance. The original's `cfg_strength` is this value minus one: its default of 7.5 is 8.5 here. Guidance is applied only while the noise level is between 0.5 and 0.95, as in the original; outside that range the model is called once per step.

```py
mesh = pipe(prompt="a wooden treasure chest", guidance_scale={"structure": 8.5, "latent": 4.0}, num_inference_steps=12).meshes[0]
```

`negative_prompt` sets what guidance steers away from. The original uses the empty prompt.

### The raw mesh and the export step

`output_type="raw"` returns the mesh as FlexiCubes extracts it: a few hundred thousand triangles in the model's frame, z up inside `[-0.5, 0.5]^3`, with the colour of every vertex in `vertex_attrs["color"]`. `pipe.mesh_processor.postprocess` finishes it, as many times as needed:

```py
out = pipe(prompt="a small red robot", output_type="raw")
preview = pipe.mesh_processor.postprocess(out.raw_meshes[0], face_count=10_000, texture_size=512)
final = pipe.mesh_processor.postprocess(out.raw_meshes[0], face_count=100_000, texture_size=2048)
```

The export step simplifies the mesh to 5% of its faces, the share the original's export keeps, unless `face_count` gives a number; then it drops small floating pieces, unwraps the mesh and bakes the vertex colours into a texture. Unlike the original's, it does not remove the faces that cannot be seen from outside, and does not fill holes.

## Speed and memory

Measured on an RTX PRO 6000 with the default 25 steps per stage, the models kept on the GPU:

| Precision | Generation (`output_type="raw"`) | Export | Peak GPU memory |
|---|---|---|---|
| `dtype="auto"` | 6 s for a shape of 9,000 voxels, 13–18 s for one of 27,000 | 3–10 s | 7–11 GB |
| `torch.float32` | 27–61 s | 4–9 s | 11–17 GB |

The raw mesh has 300,000 to 1,000,000 triangles, depending on the shape.

## Checked against the original

The port was compared with the original code on three prompts, stage by stage, on CUDA (`tests/parity/test_trellis_text_parity.py`):

- In the released precision, the text tokens, the structure model, its whole sampling and the occupied voxels equal the original's exactly. The latent model differs by 0.07% per call, where two calls of the original differ by 0.05%, and the mesh decoder by 0.26%.
- The mesh extraction returns the original's faces in the original's order, with the same vertices.
- From a prompt and the same noise, the raw mesh has the original's face count to within 0.02%.
- In float32 the GPU itself is not repeatable (2% between two identical calls of a flow model), and the port is within that noise; the decoder matches to 2e-4.

The export step has no counterpart to compare with, since the original's bakes its texture another way.

## Precision

The weights were released to run the blocks of the three sculptors models in float16, with the layers around them and the text encoder in float32. That is what the default `dtype="auto"` loads. Pass `dtype=torch.float32` for a CPU.

## TrellisTextTo3DPipeline

[[autodoc]] TrellisTextTo3DPipeline
    - all
    - __call__
    - encode_prompt
    - sample_structure
    - sample_latent
    - decode_latents

## TrellisOutput

[[autodoc]] pipelines.trellis.pipeline_trellis_text_to_3d.TrellisOutput
