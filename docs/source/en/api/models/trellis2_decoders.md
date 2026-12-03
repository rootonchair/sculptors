# TRELLIS.2 decoders

The two decoders of [TRELLIS.2](../pipelines/trellis2), also used unchanged by [Pixal3D](../pipelines/pixal3d). Both are ports from [microsoft/TRELLIS.2](https://github.com/microsoft/TRELLIS.2) (MIT).

## Trellis2StructureDecoder

Dense 3D convolutions that turn the 16^3 structure latent into occupancy on a 64^3 grid. A positive value means the voxel is occupied.

[[autodoc]] Trellis2StructureDecoder
    - forward

## Trellis2SparseDecoder

Sparse convolutions on the occupied voxels that turn a latent grid into a grid 16 times finer. The same class decodes both latents:

| Component | Output channels | Meaning |
|---|---|---|
| `shape_decoder` | 7 | a flexible dual grid: a vertex offset per voxel, three edge flags and a quad-splitting weight, turned into a mesh by `sculptors.geom.dual_grid.flexible_dual_grid_to_mesh` |
| `texture_decoder` | 6 | base colour, metallic, roughness and alpha per voxel |

Each upsampling step splits a voxel into the children the shape decoder predicts as occupied. The texture decoder does not predict splits: it follows the shape decoder's, passed as `guide_subs`.

The sparse convolution is the library's own, in pure PyTorch; the original uses a compiled extension. The released weights run the blocks in float16.

[[autodoc]] Trellis2SparseDecoder
    - forward
    - upsample
    - normalize
    - denormalize
