# TriFlow

TriFlow was proposed in [TriFlow: Generating Artist-Like 3D Mesh Topology via Nearest-Vertex Vector Fields](https://huggingface.co/papers/2606.20131) by Haoxuan Li, Ziya Erkoç, Daniele Sirigatti, Vladislav Rosov, Lei Li, Angela Dai and Matthias Nießner (ECCV 2026).

The original code is at [DerKleineLi/triflow](https://github.com/DerKleineLi/triflow) and the weights at [lihcxr/TriFlow](https://huggingface.co/lihcxr/TriFlow), both under the Automotive Development Public Non-Commercial License (ADPNCL) v1.0: non-commercial use only. Its sparse VAEs are those of [Direct3D-S2](https://github.com/DreamTechAI/Direct3D-S2) and its flow transformer that of [TRELLIS](https://github.com/microsoft/TRELLIS), both MIT.

## Overview

[`TriFlowPipeline`] rebuilds a mesh with a compact triangle topology close to an artist's: edge loops that follow the shape, and triangles that pair into quads.

TriFlow represents topology as a nearest-vertex vector field (NVF): on every voxel the surface passes through, the offset to the vertex of the target mesh that is nearest. The input is scaled into a 512^3 grid. The SDF VAE encodes the band of its signed distance field to a latent on a 64^3 grid; the flow transformer, conditioned on that latent, a target face count and a target quad ratio, samples the latent of the field; the NVF VAE decodes it on the surface voxels. The mesh processor then turns the field into a mesh: it smooths the field, groups the vertices of a dense copy of the input around seeds by a watershed, and simplifies that copy by constrained quadric edge collapse.

| | |
|---|---|
| Task | `mesh-to-mesh` |
| Components | `sdf_vae` and `nvf_vae` ([`Direct3DS2SparseVAE`]), `transformer` ([`TriFlowTransformer`]), `scheduler` ([`FlowMatchEulerScheduler`]). The `mesh_processor` is a [`TriFlowMeshProcessor`] |
| Stages | `field`: 50 steps, no guidance |
| `output_type` | `"mesh"`, `"field"`, `"latent"` |
| Download | 1.3 GB |
| Result | A mesh of about `face_count` triangles (4000 by default) at the scale and position of the input |

## Usage

```py
import sculptors as sc

pipe = sc.Pipeline.from_pretrained("sculptors-community/TriFlow").to("cuda")
mesh = pipe(sc.load_mesh("scan.obj"), face_count=4000, quad_ratio=0.95).meshes[0]
sc.export_to_obj(mesh, "retopo.obj")
```

The face count is a target. It conditions the model and bounds the final simplification, which stops earlier when a collapse would exceed the error threshold or break a group.

`quad_ratio` is the share of triangles that should pair into quads; the original's default is 0.95. The original can also take the ratio of the input mesh, measured with meshiki; that is not ported, so pass a value.

### Precision

By default the pipeline runs as the original's `inference.py` does: float32 weights, networks under float16 autocast. On CUDA its samplings then land as close to the original's as two runs of the original land to each other (about 1e-3). For full float32, load with `dtype=torch.float32`, or set `pipe.autocast_dtype = None`.

### Where time goes

On a 512^3 grid the geometry runs on the CPU and takes about as long as the networks: around 10 s of preprocessing (voxels, the signed distance band, splitting the input's long edges) and 30 s of reconstruction, most of it the constrained edge collapse. The collapse is a Python port of TriFlow's fork of pyfqmr and gives the same result; when the compiled fork is installed it is used instead:

```bash
pip install git+https://github.com/DerKleineLi/pyfqmr-triflow
```

> [!WARNING]
> The original prepares its input with MeshLib and Open3D. The ports here voxelize with Open3D's own triangle-box test, but two MeshLib steps are replaced by simpler ones: short edges of the input are collapsed in passes rather than in the order of their error, and the dense mesh is made by splitting all long edges at once, without the edge flips MeshLib makes. Both keep the vertices on the input's surface; the triangles of the dense mesh, and so the details of the result, differ. Compare results on metrics, not vertex by vertex.

## Results against the original

Every stage was compared with the original on five inputs on CUDA, in float32 and in the original's float16 autocast, without MeshLib (`tests/parity/test_triflow_parity.py`):

| Stage | Result |
|---|---|
| Voxelization | equal to Open3D's |
| SDF encoder | within 4e-4 |
| Flow model, and its 50-step sampling | within 5e-5 |
| NVF decoder | compared voxel by voxel |
| Final meshes | on the same surface (within 0.02 voxel on average), face counts within 0.6% |

The preprocessing is the library's own, as described above, so the final meshes are compared on their surface and face count, not vertex by vertex. See [How models are verified](../../conceptual/parity).

## TriFlowPipeline

[[autodoc]] TriFlowPipeline
    - all
    - __call__
    - encode_shape
    - sample_field_latent
    - decode_latents

## TriFlowOutput

[[autodoc]] pipelines.triflow.pipeline_triflow.TriFlowOutput
