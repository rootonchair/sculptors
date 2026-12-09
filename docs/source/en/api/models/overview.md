# Models

sculptors provides pretrained models as `torch.nn.Module` classes with a config. They are the networks inside the pipelines, and each can be loaded and called on its own.

All models inherit from [`ModelMixin`] and [`ConfigMixin`]. [`ModelMixin`] loads and saves a folder holding `config.json` and `model.safetensors`; the config is the arguments of the model's `__init__`, available as `model.config`. The models are ports: their parameter names and layouts match the original checkpoints, so the authors' weights load unchanged, and each is compared with its original in a parity test.

| Model | Used by | Role |
|---|---|---|
| [`TripoSGTransformer`](triposg_transformer) | TripoSG | Flow transformer over a set of latent tokens |
| [`TripoSGVAE`](triposg_vae) | TripoSG | Latent tokens to and from a signed distance field |
| [`Trellis2FlowTransformer`](trellis2_flow_transformer) | TRELLIS.2, Pixal3D | Flow transformer over voxel tokens; one class for every stage |
| [`Trellis2StructureDecoder`](trellis2_decoders) | TRELLIS.2, Pixal3D | Structure latent to occupancy |
| [`Trellis2SparseDecoder`](trellis2_decoders) | TRELLIS.2, Pixal3D | A latent on voxels to a flexible dual grid, or to PBR attributes |
| `IdolTransformer` | IDOL | Flow transformer over latent, image and camera tokens, with rotary positions predicted per layer |
| `IdolOctreeDecoder` | IDOL | A latent to anchor points, by the split probabilities of octree cells |
| `IdolGaussianDecoder` | IDOL | Anchor points to 3D Gaussians |
| `AutoencoderKLFlux2Encoder` | IDOL | The FLUX.2 VAE's encoder: images to normalised, patchified latents |
| [`TrellisStructureFlowTransformer`](trellis_flow_transformers) | TRELLIS | Flow transformer over a dense latent grid |
| [`TrellisLatentFlowTransformer`](trellis_flow_transformers) | TRELLIS | Flow transformer over a latent on voxels, between pooling convolution blocks |
| [`TrellisMeshDecoder`](trellis_mesh_decoder) | TRELLIS | A latent on voxels to FlexiCubes features on a four times finer grid |
| `Hunyuan3DTransformer` | Hunyuan3D 2.1 | Flow transformer over latent tokens, with long skips and mixture-of-experts layers |
| `Hunyuan3D2Transformer` | Hunyuan3D 2.0, 2mini, 2mv | Flux-style flow transformer with double- and single-stream blocks; guidance embedding in the distilled variants |
| `Hunyuan3DShapeVAE` | Hunyuan3D 2.1 | Latent tokens to an occupancy field queried at points (decoder only) |
| [`TriFlowTransformer`](triflow_transformer) | TriFlow | Flow transformer over a latent on voxels, conditioned on a shape latent on voxels |
| [`Direct3DS2SparseVAE`](direct3d_s2_vae) | TriFlow | Features on a fine voxel grid to and from a latent eight times coarser |
| [`NAFUpsampler`](naf_upsampler) | Pixal3D | Image-guided upsampling of patch features |
| [`BiRefNet`](birefnet) | any image-to-3D pipeline | Background removal |

The image encoders, DINOv2 and DINOv3, are 🤗 Transformers models and are loaded through that library.

## Load a model

A model loads from a pipeline folder with `subfolder`, or from a folder of its own.

```py
import sculptors as sc

transformer = sc.TripoSGTransformer.from_pretrained(folder, subfolder="transformer")
flow = sc.Trellis2FlowTransformer.from_pretrained(folder, subfolder="shape_transformer_1024")
```

Here `folder` is a pipeline folder in the sculptors layout, such as the one a first [`Pipeline.from_pretrained`] writes under `~/.cache/sculptors`. See [Loading pipelines](../../using/loading).

A model comes back in evaluation mode on the CPU. The weights are loaded strictly: a missing or an unexpected parameter is an error.

## Outputs

A model returns an output object from `forward`, and from `encode` and `decode` when it has them. Pass `return_dict=False` for a plain tuple, which is what the pipelines do.

```py
out = transformer(latents, timestep, image_tokens)                           # a TransformerOutput
prediction = out.sample
prediction = transformer(latents, timestep, image_tokens, return_dict=False)[0]
```

| Model | Call | Output |
|---|---|---|
| [`TripoSGTransformer`], [`Trellis2FlowTransformer`], [`TrellisStructureFlowTransformer`], [`TrellisLatentFlowTransformer`] | `forward` | [`TransformerOutput`]: `sample` |
| [`TripoSGVAE`] | `encode` | [`EncoderOutput`]: `latents` |
| [`TripoSGVAE`] | `decode` | [`DecoderOutput`]: `sample` |
| [`Trellis2StructureDecoder`], [`TrellisMeshDecoder`] | `forward` | [`DecoderOutput`]: `sample` |
| [`Trellis2SparseDecoder`] | `forward` | [`SparseDecoderOutput`]: `sample`, `subdivisions` |
| [`NAFUpsampler`] | `forward` | [`UpsamplerOutput`]: `sample` |
| [`BiRefNet`] | `forward` | [`SegmentationOutput`]: `logits` |

## Precision

Several original models run their blocks in half precision and keep the layers around them in float32: the input and output layers, the norms, the embeddings. [`ModelMixin.cast`] reproduces that, and `from_pretrained` applies the precision recorded in the model's config by default (`dtype="auto"`).

| Model | Released precision of the blocks |
|---|---|
| [`Trellis2FlowTransformer`] | bfloat16 |
| [`Trellis2StructureDecoder`], [`Trellis2SparseDecoder`] | float16 |
| [`TrellisStructureFlowTransformer`], [`TrellisLatentFlowTransformer`], [`TrellisMeshDecoder`] | float16 |
| [`TripoSGTransformer`], [`TripoSGVAE`] | float16, the whole model |
| [`NAFUpsampler`], [`BiRefNet`] | none recorded: float32 unless a `dtype` is given |

## ModelMixin

[[autodoc]] ModelMixin
    - all
    - from_pretrained
    - save_pretrained
    - cast
    - torso_dtype
    - device
    - dtype
    - num_parameters

## TransformerOutput

[[autodoc]] TransformerOutput

## EncoderOutput

[[autodoc]] EncoderOutput

## DecoderOutput

[[autodoc]] DecoderOutput

## SparseDecoderOutput

[[autodoc]] SparseDecoderOutput

## UpsamplerOutput

[[autodoc]] UpsamplerOutput

## SegmentationOutput

[[autodoc]] SegmentationOutput
