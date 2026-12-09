# Hunyuan3D

Hunyuan3D 2.1 was proposed in [Hunyuan3D 2.1: From Images to High-Fidelity 3D Assets with Production-Ready PBR Material](https://huggingface.co/papers/2506.15442) by the Tencent Hunyuan3D team.

The original code is at [Tencent-Hunyuan/Hunyuan3D-2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1) and the weights at [tencent/Hunyuan3D-2.1](https://huggingface.co/tencent/Hunyuan3D-2.1), under the Tencent Hunyuan 3D 2.1 community licence, which does not apply in the European Union, the United Kingdom and South Korea.

## Overview

[`Hunyuan3DPipeline`] generates an untextured mesh from an image with the shape model of Hunyuan3D 2.1. A flow transformer with mixture-of-experts layers denoises 4,096 latent tokens conditioned on DINOv2-large image tokens; the shape VAE decodes them to an occupancy field, which is sampled near its surface and turned into a mesh.

| | |
|---|---|
| Task | `image-to-3d` |
| Components | `image_processor` ([`Hunyuan3DImageProcessor`]), `image_encoder` (DINOv2-large, from 🤗 Transformers), `transformer` ([`Hunyuan3DTransformer`]), `vae` ([`Hunyuan3DShapeVAE`]), `scheduler`, `background_remover` (optional) |
| Stages | `shape`: 50 steps, guidance scale 5 |
| `output_type` | `"mesh"`, `"sdf"`, `"latent"` |
| Precision | float16, as the original (`dtype=torch.float32` for float32) |

## Usage

```py
import torch
import sculptors as sc

pipe = sc.Pipeline.from_pretrained("sculptors-community/Hunyuan3D-2.1").to("cuda")
mesh = pipe(image=sc.load_image("object.png"), generator=torch.Generator("cuda").manual_seed(0)).meshes[0]
sc.export_to_glb(mesh, "object.glb")
```

On CUDA in float16 every stage equals the original's to the bit, from the preprocessed image to the occupancy field. The preprocessing is exact when OpenCV is installed (`pip install opencv-python-headless`); without it PyTorch's resizes stand in and the image differs by a few levels at edges. The mesh is extracted by the library (the field sampled near its surface, surface nets) where the original runs marching cubes on a dense 385³ grid: the meshes lie on the same surface but their vertices differ.

## Hunyuan3D 2.0, 2mini and 2mv

[`Hunyuan3D2Pipeline`] runs the shape models of [Hunyuan3D 2.0](https://huggingface.co/papers/2501.12202) and 2mini, and [`Hunyuan3D2MVPipeline`] those of 2mv, which take several views of one object. Their transformer, [`Hunyuan3D2Transformer`], is a Flux-style DiT with double- and single-stream blocks over DINOv2-giant tokens; the VAE, the preprocessing and the mesh extraction are those of 2.1. The weights ([tencent/Hunyuan3D-2](https://huggingface.co/tencent/Hunyuan3D-2), [-2mini](https://huggingface.co/tencent/Hunyuan3D-2mini), [-2mv](https://huggingface.co/tencent/Hunyuan3D-2mv)) are under the Tencent Hunyuan 3D 2.0 community licence, which does not apply in the European Union, the United Kingdom and South Korea.

| Variant | What changes | Defaults |
|---|---|---|
| 2.0, 2mini, 2mv | classifier-free guidance | 50 steps, guidance scale 5 |
| fast | the guidance scale is an input of the transformer (one pass per step) | 50 steps, guidance scale 5 |
| turbo | as fast, and a few-step schedule ([`FlowMatchConsistencyScheduler`]) | 5 steps |
| turbo VAEs (FlashVDM) | a narrower point decoder, for faster decoding | converted with `--vae hunyuan3d-vae-v2-0-turbo` |

```py
pipe = sc.Pipeline.from_pretrained("sculptors-community/Hunyuan3D-2mini-Turbo").to("cuda")
mesh = pipe(image=sc.load_image("object.png")).meshes[0]

mv = sc.Pipeline.from_pretrained("sculptors-community/Hunyuan3D-2mv").to("cuda")
mesh = mv(image={"front": front, "left": left, "back": back}).meshes[0]  # any of front, left, back, right
```

On CUDA in float16, every stage of 2mini, 2mini-turbo (with its turbo VAE) and 2mv-fast equals the original's to the bit on two inputs each, the samplings included; the other variants share these paths with other weights. FlashVDM's adaptive selection of latent tokens per region is not ported: it trades exactness for speed, and the library already samples the field near its surface only.

## Hunyuan3DPipeline

[[autodoc]] Hunyuan3DPipeline
    - all
    - __call__
    - encode_image
    - decode_latents

## Hunyuan3D2Pipeline

[[autodoc]] Hunyuan3D2Pipeline
    - all
    - __call__

## Hunyuan3D2MVPipeline

[[autodoc]] Hunyuan3D2MVPipeline
    - all
    - encode_image
