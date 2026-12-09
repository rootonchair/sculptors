# How models are verified

A model is called supported in sculptors when a parity test compares it with its original repository. This page explains what those tests compare, how to read their results, and how to run them. It also explains why "identical" is sometimes the right expectation and sometimes not.

## What is compared

The original code is run once, in its own environment, on five fixed inputs. It writes fixtures: the preprocessed image, the starting noise, and the output of every stage. The port is then run on the same inputs and its outputs are compared with those fixtures.

Each stage is compared on its own, fed with the original's output of the stage before. A difference therefore points at one stage and cannot hide behind another.

| Stage | Compared |
|---|---|
| Preprocessing | The pixels the image encoder receives |
| Image encoding | The conditioning tokens |
| One call of each model | The prediction for the stored noise at a fixed timestep |
| The sampling loop | The latents after the first steps, and after all of them, from the stored noise |
| Decoding | The decoded field, voxels or mesh, from the original's latents |
| The whole chain | The final shape, from the image and the stored noise |

## Why results are not always identical

Two implementations of the same arithmetic agree to the last bit only when they perform the same operations in the same order, on the same device, in the same precision. Three things get in the way.

**The GPU does not reproduce itself in float32.** On the test GPU, two float32 calls of the *original* TripoSG transformer on the same input differ from each other by 0.4%. For TRELLIS.2's flow models the figure is 0.6–1.4%. No port can agree with the original more closely than the original agrees with itself, so the float32 tolerances are set to that noise. In float64, where the noise is absent, the TripoSG port and the original agree exactly.

**Sampling amplifies rounding.** A denoising loop feeds each step's output into the next. Changing TripoSG's starting noise by one part in a million moves its final latents by several percent, and after 50 steps the latents differ from the original's by 10–20%. The end of a loop is therefore compared through the decoded shape, not value by value: over 98% of sampled points fall on the same side of the surface.

**Half precision turns a last-bit difference into a visible one.** In the released precision of TRELLIS.2 and Pixal3D, the flow models and the three samplings match the original bit for bit. Getting there required the arithmetic around the models to follow the original's order too: where the timestep embedding is computed, the precision of the schedule, the form of the guidance rescaling. A block in bfloat16 turns a difference in the last bit of its input into a 1% difference in its output.

## What the tests show

Each pipeline's page reports its own results. In summary:

| Model | Released or half precision on CUDA | float32 on CUDA |
|---|---|---|
| TripoSG | Single calls of the transformer and the VAE identical; final shapes 99.7–100% the same | Within the GPU's own noise; final shapes 99.7–99.9% the same |
| TRELLIS.2 | Flow models and all samplings identical; float16 decoders within their rounding | Within the GPU's own noise |
| Pixal3D | Conditioning, flow models and all samplings identical | Within the GPU's own noise |
| TRELLIS (text) | Text tokens, the structure model, its sampling and the voxels identical; latent model and decoder within their rounding (0.07% and 0.26%); mesh extraction identical | Within the GPU's own noise; decoder within 2e-4, mesh extraction identical |
| Hunyuan3D 2.1 (shape) | Every stage on 5 inputs in the released float16, from the preprocessed image to the occupancy field, identical; meshes from the library's extraction lie on the original's surface | not run |
| Hunyuan3D 2.0 family | 2mini, 2mini-turbo with its turbo VAE, and 2mv-fast on 2 inputs each in float16, the whole sampling included, identical | not run |
| IDOL | Every stage on 5 inputs identical to the original's eager model, random draws included; BiRefNet masks in float16 differ on 0.2% of pixels | not run |
| TriFlow | Every stage on 5 inputs, in float32 and in the original's float16 autocast (the two columns together): voxels equal to Open3D's; SDF encoder within 4e-4; flow model and its 50-step sampling within 5e-5; final meshes on the same surface (within 0.02 voxel on average), face counts within 0.6%. Preprocessing is the library's own (the original uses MeshLib) | see the previous column |
| BiRefNet | not run | Network within 1e-5; every mask pixel equal (CPU and Apple GPU) |

## What is deliberately different

A port may improve on a step where the original depends on something the library avoids, or where the original has a defect. Each such difference is stated on the model's page.

- **Surface extraction of TripoSG** is the library's own. The original's uses a compiled extension. The meshes agree in shape, not vertex for vertex.
- **The export step of TRELLIS.2** rebuilds, simplifies and unwraps with the library's own code. Reading the voxels and baking agree with the original numerically; the exported meshes differ in triangulation and were compared by eye.
- **The background remover** offered for TripoSG is BiRefNet, whose licence permits commercial use. The original uses one that does not.

## What was not checked

Stating the gaps is part of the method. At the time of writing:

- `TripoSGVAE.encode` was not compared with the original.
- The export step of TRELLIS.2 and Pixal3D is not repeatable to the bit on CUDA, so two exports of one generation differ slightly there. It is repeatable on the CPU.
- The `"1024"` pipeline type of TRELLIS.2 ran, and each model it uses was compared, but the type as a whole was not.
- The orientation of Pixal3D's export was reproduced from the original's code and not checked against a file exported by the original.
- For TRELLIS.2 the reference ran with the plain PyTorch path of the original's sparse convolution, because its compiled kernels did not build on the test machine.
- The fixtures are not published, so the results cannot be reproduced by someone else without building each original.

## Run the parity tests

The tests are marked `parity` and are left out of the default run. They need the weights and the fixtures.

```bash
pytest -m parity
```

1. **Make the fixtures.** Each model has a script in `tests/parity` that is run with the original repository installed, for example `tests/parity/make_triposg_fixtures.py`. It writes the inputs, the noise and the reference outputs.
2. **Point the tests at them.** The fixtures are read from `~/.cache/sculptors/parity/<model>`, or from the folder named by an environment variable:

| Model | Variable |
|---|---|
| TripoSG | `SCULPTORS_PARITY_DIR` |
| TRELLIS.2 | `SCULPTORS_TRELLIS2_PARITY_DIR` |
| Pixal3D | `SCULPTORS_PIXAL3D_PARITY_DIR` |
| TRELLIS (text) | `SCULPTORS_TRELLIS_TEXT_PARITY_DIR` |
| Hunyuan3D 2.1 | `SCULPTORS_HUNYUAN3D_PARITY_DIR` |
| Hunyuan3D 2.0 family | `SCULPTORS_HUNYUAN3D2_PARITY_DIR` |
| IDOL | `SCULPTORS_IDOL_PARITY_DIR` |
| TriFlow | `SCULPTORS_TRIFLOW_PARITY_DIR` |
| BiRefNet | `SCULPTORS_BIREFNET_PARITY_DIR` |

The weights are loaded from the converted repositories, or from the folder a conversion script wrote when `SCULPTORS_TRIPOSG_PIPELINE`, `SCULPTORS_TRELLIS2_PIPELINE`, `SCULPTORS_PIXAL3D_PIPELINE`, `SCULPTORS_TRELLIS_TEXT_PIPELINE`, `SCULPTORS_HUNYUAN3D_PIPELINE`, `SCULPTORS_IDOL_PIPELINE` or `SCULPTORS_TRIFLOW_PIPELINE` names one. The Hunyuan3D 2.0 tests read their converted folders from `SCULPTORS_HUNYUAN3D2_PIPELINES`.

3. **Run.** A test whose fixtures or weights are absent is skipped, so a run with nothing skipped is a full comparison.

`tests/parity/report_triposg.py` and `report_trellis2.py` print the measured differences as numbers, which is where the figures in this documentation come from.
