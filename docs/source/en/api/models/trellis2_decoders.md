# TRELLIS.2 decoders

The two decoders of the [TRELLIS.2 pipeline](../pipelines/trellis2), used unchanged by [Pixal3D](../pipelines/pixal3d). Both are ports from [microsoft/TRELLIS.2](https://github.com/microsoft/TRELLIS.2) (MIT).

## Trellis2StructureDecoder

Dense 3D convolutions that turn the 16^3 structure latent into occupancy logits on a 64^3 grid. A positive value means the voxel is occupied. The pipeline pools the result down to the grid the shape model works on.

TRELLIS.2 reuses the checkpoint released with the first TRELLIS, introduced in [Structured 3D Latents for Scalable and Versatile 3D Generation](https://huggingface.co/papers/2412.01506).

[[autodoc]] Trellis2StructureDecoder
    - forward

## Trellis2SparseDecoder

The sparse decoder introduced in [Native and Compact Structured Latents for 3D Generation](https://huggingface.co/papers/2512.14692). Sparse convolutions on the occupied voxels turn a latent grid into a grid 16 times finer. The same class decodes both latents:

| Component | Output channels | Meaning |
|---|---|---|
| `shape_decoder` | 7 | A flexible dual grid: a vertex offset in each voxel, three edge flags, and a quad-splitting weight. `sculptors.geom.dual_grid.flexible_dual_grid_to_mesh` turns it into a mesh |
| `texture_decoder` | 6 | Base colour, metallic, roughness and alpha in each voxel |

Each upsampling step splits a voxel into eight children and keeps the ones that exist. The shape decoder predicts which do. The texture decoder does not: it follows the shape decoder's predictions, passed as `guide_subs`, so that the texture lands on the voxels of the shape.

```py
out = shape_decoder(shape_latent)
raw, subs = out.sample, out.subdivisions                   # a SparseTensor with 7 features, and the splits
pbr = texture_decoder(texture_latent, guide_subs=subs).sample  # a SparseTensor with 6 features on the same voxels
```

[`~Trellis2SparseDecoder.upsample`] runs only the first upsampling steps, to find which finer voxels exist. The cascade uses it to choose the voxels of its second shape sampling.

The flow models work on normalised latents; [`~Trellis2SparseDecoder.normalize`] and [`~Trellis2SparseDecoder.denormalize`] convert with the statistics stored in the decoder's config.

The sparse convolution is the library's own, written in PyTorch; the original uses a compiled extension. The released weights run the blocks in float16. In that precision the decoder's values differ from the original's by 4–9%, which is float16 rounding: the two sum the 27 taps of a convolution in a different order, and the library's float32 decoder is as far from the original's float16 output as its float16 decoder is.

[[autodoc]] Trellis2SparseDecoder
    - forward
    - upsample
    - normalize
    - denormalize
