# TripoSGVAE

The shape VAE of [TripoSG](../pipelines/triposg). It works on a set of latent tokens, not on a grid:

- **`encode`** turns points sampled on a surface, with their normals, into latent tokens.
- **`decode`** turns tokens and query points into one signed value per point: negative inside, zero on the surface.

Decoding is done in two steps so that a shape can be queried many times: `decode_latents` once, then `query` for each batch of points. The pipeline queries only near the surface, through [`geom.sample_field`].

It is a port of `TripoSGVAEModel` from [VAST-AI-Research/TripoSG](https://github.com/VAST-AI-Research/TripoSG) (MIT).

<Tip warning={true}>

`encode` uses the library's own farthest-point sampling in place of `torch_cluster`. Reconstructions have not been compared with the original's.

</Tip>

## TripoSGVAE

[[autodoc]] TripoSGVAE
    - encode
    - decode_latents
    - query
    - decode
