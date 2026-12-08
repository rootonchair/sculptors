# Trellis2FlowTransformer

The flow transformer introduced in [Native and Compact Structured Latents for 3D Generation](https://huggingface.co/papers/2512.14692). It is the denoiser of every stage of the [TRELLIS.2](../pipelines/trellis2) and [Pixal3D](../pipelines/pixal3d) pipelines.

It is a transformer over a set of voxel tokens, with rotary position embeddings computed from the integer voxel coordinates and cross-attention to image tokens. One class serves every stage; the stages differ in their channels and in which voxels the tokens sit on.

| Component | Tokens | `in_channels` → `out_channels` | Trained at |
|---|---|---|---|
| `structure_transformer` | every voxel of a dense 16^3 grid | 8 → 8 | 16 |
| `shape_transformer_512` | the occupied voxels | 32 → 32 | 32 |
| `shape_transformer_1024` | the occupied voxels | 32 → 32 | 64 |
| `texture_transformer_512`, `texture_transformer_1024` | the same voxels | 64 → 32: the shape latent is appended to the noisy texture latent | 32, 64 |

Every released model has 30 blocks of 1536 channels with 12 heads.

The model is a port of `SparseStructureFlowModel` and `SLatFlowModel` from [microsoft/TRELLIS.2](https://github.com/microsoft/TRELLIS.2) (MIT). The original keeps a dense copy and a sparse copy of the architecture; the parameter names here match both checkpoints.

```py
import torch
import sculptors as sc

flow = sc.Trellis2FlowTransformer.from_pretrained(folder, subfolder="shape_transformer_512").to("cuda")

coords = torch.randint(0, 32, (5000, 3), device="cuda")     # the voxels the tokens sit on
tokens = torch.randn(1, 5000, 32, device="cuda")
image_tokens = torch.randn(1, 1029, 1024, device="cuda")
velocity = flow(tokens, torch.tensor(500.0, device="cuda"), image_tokens, coords).sample
velocity.shape
# torch.Size([1, 5000, 32])
```

## Pixal3D

With `proj_channels` set, each block adds image features projected onto its tokens to the result of its image attention, and `forward` takes them as `projected_states`. This is the only architectural change Pixal3D makes. Its structure model takes 1024 projected channels and its later models 2048.

## Precision

The released weights run the linear layers of the blocks in bfloat16 and keep the input, timestep and output layers in float32. `dtype="auto"` reproduces that, and in that precision one call of the model equals the original's bit for bit on CUDA.

## Trellis2FlowTransformer

[[autodoc]] Trellis2FlowTransformer
    - forward
