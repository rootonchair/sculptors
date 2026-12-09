# Speed and precision

The precision a model runs in decides most of its speed, and for the ported models it also decides how closely the result matches the original. This guide covers which precision to use and what each stage costs.

## Use the released precision

The weights of TRELLIS.2 and Pixal3D were released to run in a mix of precisions: the blocks of the flow transformers in bfloat16 and of the decoders in float16, with the input and output layers around them in float32. `dtype="auto"`, the default, loads that mix. TripoSG's authors run it in float16, and `"auto"` gives that. Pass `dtype=torch.float32` for float32.

```py
import sculptors as sc

pipe = sc.Pipeline.from_pretrained("sculptors-community/TRELLIS.2-4B")
```

It is the setting to use, for two reasons measured on an RTX PRO 6000:

| | `dtype="auto"` | float32 |
|---|---|---|
| Generation time per shape, TRELLIS.2 `"1024_cascade"` | 37–60 s | 100–170 s |
| Agreement with the original, one call of a flow model | identical, bit for bit | within 0.6–1.4% |
| Repeating a call | identical | differs by as much as it differs from the original |

Float32 is not more faithful here. On that GPU float32 results vary from run to run, and the released precision does not.

For TripoSG, which has no recorded release precision, pass `torch.float16`:

| | float16 | float32 |
|---|---|---|
| Time per sampling step | 0.16 s | 1.4 s |
| Surface extraction at 512 | 1.1 s | 18–33 s, measured before the surface sampling fix of 2026-12-04 |

## What a call costs

<hfoptions id="cost">
<hfoption id="TripoSG">

One sampling of 50 steps, then surface extraction.

| Part | Cost | Scales with |
|---|---|---|
| Sampling | 0.16 s per step in float16 | `num_inference_steps`; doubled by guidance |
| Surface extraction | 0.5 s at 256, 1.1 s at 512, 4.3 s at 1024 | `resolution` |
| Simplification, with `face_count` | not measured | the size of the extracted mesh |

</hfoption>
<hfoption id="TRELLIS.2 and Pixal3D">

Three or four samplings of 12 steps each, two decoders, then the export step.

| Part | Cost | Scales with |
|---|---|---|
| Samplings and decoders | 37–60 s for `"1024_cascade"` | `num_inference_steps`, the number of voxels, `pipeline_type` |
| Decoders alone | about 4 s of 25 s on one shape | the number of voxels |
| Export step | 52–55 s at the default 1,000,000 faces and 4096 px textures; 47–48 s at 200,000 faces and 2048 px | the size of the raw mesh, `face_count`, `texture_size` |

Pixal3D takes 31–43 s for `"1024_cascade"` and 73 s for `"1536_cascade"`, before the export.

A default call, export included, took 73 s for TRELLIS.2 and 67 s for Pixal3D with `"1024_cascade"`, on one image each.

</hfoption>
</hfoptions>

## Ways to make a call faster

| Change | Effect | Cost |
|---|---|---|
| `dtype="auto"` or float16 | 2–9 times faster | none on CUDA |
| Fewer steps | Proportional | Quality: below the released count the result is untested |
| `guidance_scale=1` | Half the model calls of a guided stage | Weaker adherence to the image |
| `resolution=256` (TripoSG) | Extraction in 0.5 s in place of 1.1 s; sampling is unchanged | Less surface detail |
| `pipeline_type="512"` (TRELLIS.2) | One shape sampling in place of two | Less detail |
| `output_type="raw"` (TRELLIS.2, Pixal3D) | Skips the export step, about half the time | You export later, or use the raw output |
| `texture=False` | Skips the texture sampling and decoder | No material |
| No model offloading | No weight transfers between stages | Needs all models in GPU memory |

## The export step compared with the original

The original TRELLIS.2 export uses two CUDA extensions (a mesh library and a rasteriser). The export here uses none and is somewhat slower: 48 s against 31–42 s on the same bust, with the same face budget and texture size.

## The sparse backend

The sparse voxel models run on `sculptors.sparse`: submanifold and strided convolution, down- and up-sampling, full, windowed and serialized self-attention, and cross-attention, all in PyTorch. Neighbour maps are cached on the coordinates, so a second convolution on the same voxels skips the search.

```py
import sculptors as sc
from sculptors.sparse import SparseConv3d, SparseTensor

x = SparseTensor(coords, feats, resolution=256)  # coords int32 (N, 4) = [batch, x, y, z]
y = SparseConv3d(64, 64)(x)
sc.set_backend("reference")                       # force the pure-PyTorch ops
```

The ops are tested against dense `Conv3d` and `scaled_dot_product_attention` to 1e-5. `examples/benchmark_sparse.py` times them: on an Apple M-series laptop, with 200,000 voxels and 64 channels, a cached submanifold convolution takes about 420 ms on the CPU and 200 ms on the Apple GPU.

## Not available

There is no compiled or accelerated sparse backend (such as spconv, FlexGEMM, fVDB or flash-attention): the sparse convolutions and attention are the reference implementation in PyTorch. `set_backend` and a backend registry are in place for them. `torch.compile` has not been tested with the pipelines.
