# TripoSGVAE

The shape VAE introduced in [TripoSG: High-Fidelity 3D Shape Synthesis using Large-Scale Rectified Flow Models](https://huggingface.co/papers/2502.06608). The [TripoSG pipeline](../pipelines/triposg) uses its decoder to turn latent tokens into a surface.

The VAE works on a set of latent tokens, not on a grid:

- [`~TripoSGVAE.encode`] turns points sampled on a surface, with their normals, into latent tokens.
- [`~TripoSGVAE.decode`] turns tokens and query points into one signed value per point: negative inside, zero on the surface.

The model is a port of `TripoSGVAEModel` from [VAST-AI-Research/TripoSG](https://github.com/VAST-AI-Research/TripoSG) (MIT).

## Query a shape

Decoding is split in two so that one shape can be queried many times: [`~TripoSGVAE.decode_latents`] once, then [`~TripoSGVAE.query`] for each batch of points.

```py
import torch
import sculptors as sc

vae = sc.TripoSGVAE.from_pretrained(folder, subfolder="vae", dtype=torch.float16).to("cuda")

tokens = vae.decode_latents(latents)                       # (1, 2048, 1024)
points = torch.rand(1, 100_000, 3, device="cuda") * 2 - 1  # in [-1, 1]
values = vae.query(tokens, points)                         # (1, 100000), negative inside
```

To get a mesh, sample the field near the surface and extract it. This is what the pipeline does:

```py
grid = sc.geom.sample_field(lambda p: vae.query(tokens, p[None])[0], bounds=1.005, resolution=512, device="cuda")
mesh = sc.geom.extract_surface(grid)
```

> [!WARNING]
> [`~TripoSGVAE.encode`] uses the library's own farthest-point sampling in place of `torch_cluster`. It picks the same kind of subset but not the same points, so encodings match the original's only statistically, and reconstructions have not been compared with the original's.

## TripoSGVAE

[[autodoc]] TripoSGVAE
    - encode
    - decode_latents
    - query
    - decode
