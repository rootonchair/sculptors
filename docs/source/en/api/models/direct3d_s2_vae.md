# Direct3DS2SparseVAE

The sparse VAE introduced in [Direct3D-S2: Gigascale 3D Generation Made Easy with Spatial Sparse Attention](https://huggingface.co/papers/2505.17412), in the form TriFlow uses for its SDF VAE and its nearest-vertex-field VAE. The [TriFlow pipeline](../pipelines/triflow) uses the encoder of the first and the decoder of the second.

- [`~Direct3DS2SparseVAE.encode`] pools features on the voxels of a fine grid eight times down, through convolution blocks and a transformer with attention inside shifted windows, to a latent with 16 channels.
- [`~Direct3DS2SparseVAE.decode`] runs a transformer on the latent and splits every voxel into eight, three times. Given `voxel_coords`, it keeps at every level only the voxels that contain one of them, and returns the features on those voxels in their order.

The model is a port of `SparseSDFVAE` from [DreamTechAI/Direct3D-S2](https://github.com/DreamTechAI/Direct3D-S2) (MIT), with TriFlow's changes: any number of input and output channels, channel divisors per level, and the guided decoder. Its convolutions read the original's torchsparse kernels as they are.

## Direct3DS2SparseVAE

[[autodoc]] Direct3DS2SparseVAE
    - encode
    - decode
