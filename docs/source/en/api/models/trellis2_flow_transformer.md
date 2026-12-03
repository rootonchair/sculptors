# Trellis2FlowTransformer

The flow transformer of [TRELLIS.2](../pipelines/trellis2) and [Pixal3D](../pipelines/pixal3d): a transformer over a set of voxel tokens with rotary position embeddings computed from integer voxel coordinates. One class serves every stage; the stages differ in their channels and in which voxels the tokens sit on.

| Stage | Tokens | Component names |
|---|---|---|
| Structure | every voxel of a dense 16^3 grid | `structure_flow` |
| Shape | the occupied voxels | `shape_flow_512`, `shape_flow_1024` |
| Texture | the same voxels, with the shape latent appended to the input | `texture_flow_512`, `texture_flow_1024` |

It is a port of `SparseStructureFlowModel` and `SLatFlowModel` from [microsoft/TRELLIS.2](https://github.com/microsoft/TRELLIS.2) (MIT). The original keeps a dense copy and a sparse copy of the architecture; the parameter names here match both checkpoints.

## Pixal3D

With `proj_channels` set, every block's image attention also takes `projected_states`: the image features found where each token projects into the picture. This is the only architectural difference between the two models.

## Precision

The released weights run the blocks in bfloat16 and the input, timestep and output layers in float32. `from_pretrained(..., dtype="auto")` reproduces that. In that precision one call of the model equals the original's bit for bit.

## Trellis2FlowTransformer

[[autodoc]] Trellis2FlowTransformer
    - forward
