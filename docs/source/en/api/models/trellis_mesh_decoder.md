# TrellisMeshDecoder

The mesh decoder introduced in [Structured 3D Latents for Scalable and Versatile 3D Generation](https://huggingface.co/papers/2412.01506). It is the `mesh_decoder` component of the [TRELLIS](../pipelines/trellis) pipeline.

It turns the structured latent, 8 channels on each occupied voxel of a 64^3 grid, into the features [FlexiCubes](https://huggingface.co/papers/2308.05371) extracts a mesh from, on the voxels of a 256^3 grid:

1. A transformer of 12 blocks runs on the input voxels. Each block attends inside cubic windows of 8 voxels, and every other block shifts the windows by half, as in a Swin transformer.
2. Two convolution blocks each split every voxel into eight.
3. A linear layer outputs 101 features per voxel.

| Features | Channels | Meaning |
|---|---|---|
| `sdf` | 8 | The signed field at each corner of the voxel, negative inside |
| `deform` | 8 × 3 | How far each corner moves from its place in the grid, before a tanh |
| `weights` | 21 | The FlexiCubes weights of the cube |
| `color` | 8 × 6 | A colour and a normal for each corner, before a sigmoid |

A corner belongs to up to eight voxels and takes the mean of what they say. `sculptors.geom.split_features` cuts the features apart, and `sculptors.geom.sparse_flexicubes_to_mesh` extracts the mesh; [`FlexiCubesMeshProcessor`] does both.

The model is a port of `SLatMeshDecoder` from [microsoft/TRELLIS](https://github.com/microsoft/TRELLIS) (MIT). The parameter names match the original checkpoint. The original's two other decoders, to 3D Gaussians and to a radiance field, are not ported.

```py
import sculptors as sc

decoder = sc.TrellisMeshDecoder.from_pretrained(folder, subfolder="mesh_decoder").to("cuda")
features = decoder(slat).sample                # slat: the structured latent, a SparseTensor at resolution 64
features.resolution, features.feats.shape[1]
# (256, 101)
raw_mesh = sc.FlexiCubesMeshProcessor().postprocess(features, output_type="raw")
```

## The latent's scale

The flow model works on a normalised latent. The mean and the standard deviation of each channel are in the decoder's config, and [`~TrellisMeshDecoder.denormalize`] applies them; the pipeline does it at the end of the latent stage.

## Precision

The released weights run the linear and convolution layers of the blocks in float16 and keep the input and output layers and the norms in float32. `dtype="auto"` reproduces that.

## TrellisMeshDecoder

[[autodoc]] TrellisMeshDecoder
    - forward
    - denormalize
