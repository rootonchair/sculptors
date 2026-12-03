# Models

A model is a `torch.nn.Module` with a config. Every model inherits from [`ModelMixin`], which loads and saves a folder holding `config.json` and `model.safetensors`.

The models are ports: their parameter names and layouts match the original checkpoints, so the authors' weights load unchanged, and each is compared with its original in a parity test.

| Model | Used by | Role |
|---|---|---|
| [`TripoSGTransformer`](triposg_transformer) | TripoSG | flow transformer over latent tokens |
| [`TripoSGVAE`](triposg_vae) | TripoSG | latent tokens ↔ signed distance field |
| [`Trellis2FlowTransformer`](trellis2_flow_transformer) | TRELLIS.2, Pixal3D | flow transformer over voxel tokens, one class for all stages |
| [`Trellis2StructureDecoder`](trellis2_decoders) | TRELLIS.2, Pixal3D | structure latent → occupancy |
| [`Trellis2SparseDecoder`](trellis2_decoders) | TRELLIS.2, Pixal3D | latent on voxels → shape or PBR attributes |
| [`NAFUpsampler`](naf_upsampler) | Pixal3D | image-guided upsampling of patch features |
| [`BiRefNet`](birefnet) | any image-to-3D pipeline | background removal |

The image encoders (DINOv2, DINOv3) are `transformers` models and are documented there.

## Loading a model

A model loads on its own from a pipeline repository with `subfolder`.

```python
import sculptors as sc

flow = sc.Trellis2FlowTransformer.from_pretrained(folder, subfolder="shape_flow_1024", dtype="auto")
```

- **`dtype`** casts the weights. `"auto"` uses the precision the weights were released for when the config records one.
- **`variant`** loads `model.<variant>.safetensors`.
- **Loading is strict:** a missing or unexpected parameter is an error.

## Half precision

Some original models run their blocks in half precision and keep the layers around them in float32. [`ModelMixin.cast`] reproduces that: for a model with such a torso it casts only the linear and convolution layers inside it, and everything else stays in float32.

## ModelMixin

[[autodoc]] ModelMixin
    - from_pretrained
    - cast
    - torso_dtype
    - num_parameters
