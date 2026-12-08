# TriFlowTransformer

The flow transformer introduced in [TriFlow: Generating Artist-Like 3D Mesh Topology via Nearest-Vertex Vector Fields](https://huggingface.co/papers/2606.20131). The [TriFlow pipeline](../pipelines/triflow) uses it to sample the latent of a nearest-vertex field.

It is TRELLIS's structured-latent flow transformer ([`TrellisLatentFlowTransformer`], kept as `flow_model`) whose cross-attention reads a condition on voxels: every voxel of the shape's SDF latent becomes a token, made of its projected latent, a sinusoidal embedding of its position, and the embeddings of the target face count and quad ratio. Samples in a batch can have different numbers of tokens.

The model is a port of `ShapeConditionedSlatFlowModel` from [DerKleineLi/triflow](https://github.com/DerKleineLi/triflow). The weights are under the ADPNCL v1.0, non-commercial.

## TriFlowTransformer

[[autodoc]] TriFlowTransformer
    - forward
    - condition
