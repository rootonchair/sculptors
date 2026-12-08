# TRELLIS flow transformers

The two flow transformers introduced in [Structured 3D Latents for Scalable and Versatile 3D Generation](https://huggingface.co/papers/2412.01506). They are the denoisers of the two stages of the [TRELLIS](../pipelines/trellis) pipeline.

| Class | Component | Works on | Released model |
|---|---|---|---|
| [`TrellisStructureFlowTransformer`] | `structure_transformer` | every cell of a dense 16^3 latent grid, 8 channels | 28 blocks of 1280 channels, 16 heads |
| [`TrellisLatentFlowTransformer`] | `latent_transformer` | the occupied voxels of a 64^3 grid, 8 channels | the same transformer, between convolution blocks that pool the voxels down by two and back |

Both add absolute sinusoidal position embeddings to their tokens and attend to the condition tokens, which for the text models are the 77 CLIP tokens of the prompt. Every block has its own timestep modulation.

These are the models TRELLIS.2 grew out of. [`Trellis2FlowTransformer`] differs in its position embeddings, which are rotary, in sharing one timestep modulation between the blocks, and in using one class for dense and sparse latents.

The models are ports of `SparseStructureFlowModel` and `SLatFlowModel` from [microsoft/TRELLIS](https://github.com/microsoft/TRELLIS) (MIT). The parameter names match the original checkpoints.

```py
import torch
import sculptors as sc

flow = sc.TrellisLatentFlowTransformer.from_pretrained(folder, subfolder="latent_transformer").to("cuda")

coords = torch.unique(torch.randint(0, 64, (5000, 3), device="cuda"), dim=0)        # the occupied voxels
coords = torch.cat([torch.zeros_like(coords[:, :1]), coords], 1)                     # with the index of the sample
latent = sc.SparseTensor(coords, torch.randn(len(coords), 8, device="cuda"), 64)
text_tokens = torch.randn(1, 77, 768, device="cuda")
velocity = flow(latent, torch.tensor(500.0, device="cuda"), text_tokens).sample      # a SparseTensor on the same voxels
```

## Pooling

The latent model pools every 2^3 block of voxels onto one token before its transformer. The original computes that mean with one zero too many in the sum's count: a block of `n` voxels gives their sum over `n + 1`. The released weights were trained that way, and the port does the same.

## Precision

The released weights run the linear and convolution layers of the blocks in float16 and keep the input, timestep and output layers and the norms in float32. `dtype="auto"` reproduces that.

## TrellisStructureFlowTransformer

[[autodoc]] TrellisStructureFlowTransformer
    - forward

## TrellisLatentFlowTransformer

[[autodoc]] TrellisLatentFlowTransformer
    - forward
