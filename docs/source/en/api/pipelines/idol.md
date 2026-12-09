# IDOL

IDOL was released by Sperid Labs as an open image-to-3D Gaussian splatting model.

The original code is at [speridlabs/idol-sdk](https://github.com/speridlabs/idol-sdk) and the weights at [speridlabs/idol](https://huggingface.co/speridlabs/idol), under Apache-2.0. It conditions on [DINOv3 ViT-H+/16](https://huggingface.co/facebook/dinov3-vith16plus-pretrain-lvd1689m), which is gated under its own licence, and on the FLUX.2 VAE.

## Overview

[`IdolPipeline`] turns an image of an object into 3D Gaussians, 262,144 by default. A flow transformer denoises 8,192 latent tokens together with a camera token, conditioned on DINOv3 tokens and FLUX.2 VAE tokens of the image; the rotary positions of each layer are predicted from its input. An octree decoder then divides anchor points among the cells of an octree down to level 8, and a Gaussian decoder turns each anchor into 32 Gaussians.

| | |
|---|---|
| Task | `image-to-3dgs` |
| Components | `image_processor` ([`IdolImageProcessor`]), `image_encoder` (DINOv3 ViT-H+/16, from 🤗 Transformers), `vae` ([`AutoencoderKLFlux2Encoder`]), `transformer` ([`IdolTransformer`]), `octree_decoder` ([`IdolOctreeDecoder`]), `gaussian_decoder` ([`IdolGaussianDecoder`]), `scheduler`, `background_remover` ([`BiRefNet`]) |
| Stages | `sampling`: 50 steps, guidance scale 4 (the original's `cfg_strength=3`), timestep shift 3 |
| `output_type` | `"gaussians"`, `"latent"` |
| Precision | as the original: the transformer and decoder blocks in float16 with the rest in float32, DINOv3 and the VAE in bfloat16, BiRefNet in float16, TF32 matrix products while sampling on CUDA |

## Usage

```py
import torch
import sculptors as sc

pipe = sc.Pipeline.from_pretrained("sculptors-community/IDOL").to("cuda")
out = pipe(image=sc.load_image("object.png"), generator=torch.Generator("cuda").manual_seed(42))
sc.export_to_ply(out.gaussians[0], "object.ply")
out.cameras[0]  # the predicted view of the input: yaw, pitch, radius, fov
```

The image needs no alpha channel: `background_remover` (BiRefNet, loaded from `ZhengPeng7/BiRefNet`) masks the object. For photos, a wider crop works better: `crop_margin=1.7` (the original's `mode="real"`).

The Gaussians are returned y up, inside `[-1, 1]^3`, facing +z, like the meshes of the image-to-3D pipelines; [`export_to_ply`] writes them in the layout splat viewers read. The original's frame is z up inside `[-0.5, 0.5]^3`; its PLY files hold the same Gaussians at half the size.

## Parity

On CUDA, every stage equals the original's eager model to the bit: DINOv3 and VAE tokens, the transformer, the 50-step sampling, the octree and its random draws, the Gaussian decoder. A CUDA generator seeded with `seed` makes the same random draws as the original's `seed`. The original compiles its transformer on CUDA, and compiled kernels round differently: the final latents of its compiled and eager runs differ by 1.6%, and this pipeline matches the eager one. BiRefNet in float16 rounds differently from torchvision's deformable convolution, so 0.2% of the mask's pixels differ by more than one level.

## IdolPipeline

[[autodoc]] IdolPipeline
    - all
    - __call__
    - preprocess
    - remove_background
    - encode_image
    - decode_latents

## IdolOutput

[[autodoc]] pipelines.idol.pipeline_idol.IdolOutput
