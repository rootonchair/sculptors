# sculptors

sculptors is a library of pretrained models that generate and process 3D meshes, with one API from `from_pretrained` to an exported file. It follows the design of 🤗 Diffusers: a pipeline is a set of components loaded from one folder, and a model is a `torch.nn.Module` with a config.

The library has three kinds of objects:

- **Pipelines** run a whole task in one call. Every pipeline belongs to a task (`image-to-3d`, `mesh-to-mesh`, `mesh-texturing`), and a task fixes the inputs, the result and the argument names. See the [pipelines overview](api/pipelines/overview).
- **Models** are the networks inside the pipelines. Their parameter names match the original checkpoints, so the authors' weights load unchanged. See the [models overview](api/models/overview).
- **Samplers and processors** are the weight-free components: the flow-matching samplers that drive the denoising loop, and the processors that turn an image or a mesh into model inputs.

## Supported models

A model is listed here only when a parity test compares it with its original repository.

| Pipeline | Task | Weights | Licence of code and weights |
|---|---|---|---|
| [TripoSG](api/pipelines/triposg) | image → mesh | [VAST-AI/TripoSG](https://huggingface.co/VAST-AI/TripoSG) | MIT |
| [TRELLIS.2](api/pipelines/trellis2) | image → mesh with PBR textures | [microsoft/TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B) | MIT; the DINOv3 image encoder is gated under its own licence |
| [Pixal3D](api/pipelines/pixal3d) | image → mesh with PBR textures, aligned with the image | [TencentARC/Pixal3D](https://huggingface.co/TencentARC/Pixal3D) | MIT; DINOv3 as above; the NAF upsampler is Apache-2.0 |
| [Classical retopology](api/pipelines/classical_retopology) | mesh → mesh with fewer faces | none | not a learned model |

[BiRefNet](api/models/birefnet) (MIT) is supported as the optional `background_remover` component of the image-to-3D pipelines.

The weights are the original authors'. On first load they are downloaded from the repository above and converted to the sculptors layout in `~/.cache/sculptors`; no converted weights are hosted yet.
