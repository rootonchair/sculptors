# Devices

The pipelines are written in plain PyTorch and run wherever PyTorch does. What has been checked on each kind of device differs, and this page says what.

| Device | TripoSG | TRELLIS.2 | Pixal3D | Mesh pipelines and utilities |
|---|---|---|---|---|
| CUDA | checked against the original, in float32 and float16 | checked against the original, in float32 and the released precision | checked against the original, in float32 and the released precision | work |
| Apple GPU (MPS) | checked against the original in float32; runs end to end | only the structure stage was checked | not run | work |
| CPU | not measured | not run end to end | not run | the intended device |

"Checked against the original" means the parity tests of [How models are verified](../conceptual/parity) pass on that device.

## CUDA

The measurements in this documentation were taken on an RTX PRO 6000 (Blackwell) with PyTorch 2.7. Nothing in the library is specific to that GPU.

```py
pipe = sc.Pipeline.from_pretrained("sculptors-community/TripoSG").to("cuda")
```

On CUDA, TripoSG builds and queries its extraction lattice on the GPU, which is why extraction takes about a second there.

## Apple GPUs

```py
pipe = sc.Pipeline.from_pretrained("sculptors-community/TripoSG").to("mps")
```

TripoSG runs in float32 on an M-series laptop with 24 GB of memory at about 7 s per sampling step. Surface extraction takes 180 s at resolution 512 and 100 s at 256, because off CUDA the lattice is built on the CPU and every query waits on the GPU.

> [!TIP]
> On an Apple GPU, use `resolution=256` while you iterate, and pass `dtype=torch.float32`: the default, half precision, was not checked there.

For TRELLIS.2, only the structure stage has been run and compared on an Apple GPU. The later stages have not been run there.

## CPU

The mesh processors and the functions of `sculptors.geom` run on the CPU and need no accelerator. The generators are plain PyTorch and will run on the CPU with `dtype=torch.float32` (the default precision is half, for a GPU), but that has not been timed; expect it to be much slower than an Apple GPU.

A pipeline returns its meshes on the CPU whatever device it ran on. Move a mesh with [`Mesh.to`] for GPU work such as baking.

## Choosing the device of a step

Three steps take a device of their own:

| Step | How to set it |
|---|---|
| The models | `pipe.to(device)` or `pipe.enable_model_cpu_offload(device)` |
| The export step of TRELLIS.2 and Pixal3D | The pipeline's device, or `pipe.mesh_processor.postprocess(..., device=...)` after `output_type="raw"` |
| The noise | The device of `generator`; keep it on the CPU for the same noise everywhere |
