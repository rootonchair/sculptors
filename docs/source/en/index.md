# sculptors

sculptors is a library of pretrained models that generate and process 3D meshes. It gives every model the same API, from `from_pretrained` to an exported file, and follows the design of 🤗 Diffusers: a pipeline is a set of components loaded from one folder, and a model is a `torch.nn.Module` with a config.

The library is built on three kinds of objects:

- **Pipelines** run a whole task in one call. Each belongs to a task, such as `image-to-3d`, and a task fixes the inputs, the result and the names of the arguments. Start with the [Quickstart](quicktour), then see [Image-to-3D](using/image_to_3d).
- **Models** are the networks inside the pipelines. They are ports of the original implementations with the original parameter names, so the authors' weights load unchanged. See the [models overview](api/models/overview).
- **Schedulers and processors** are the components without weights: the [schedulers](api/schedulers) drive the denoising loop, and the [processors](api/processors) turn an image or a mesh into model inputs.

Results are plain [`Mesh`] objects that every pipeline accepts and returns, so the output of one task is the input of the next.

## Supported models

A model is listed here only when a parity test compares it, stage by stage, with its original repository. [How models are verified](conceptual/parity) describes what that means.

| Pipeline | Task | Paper | Weights | Licence of code and weights |
|---|---|---|---|---|
| [TripoSG](api/pipelines/triposg) | image → mesh | [TripoSG: High-Fidelity 3D Shape Synthesis using Large-Scale Rectified Flow Models](https://huggingface.co/papers/2502.06608) | [VAST-AI/TripoSG](https://huggingface.co/VAST-AI/TripoSG) | MIT |
| [TRELLIS.2](api/pipelines/trellis2) | image → mesh with PBR textures | [Native and Compact Structured Latents for 3D Generation](https://huggingface.co/papers/2512.14692) | [microsoft/TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B) | MIT. The DINOv3 image encoder is gated under its own licence |
| [Pixal3D](api/pipelines/pixal3d) | image → mesh with PBR textures, aligned with the image | [Pixal3D: Pixel-Aligned 3D Generation from Images](https://huggingface.co/papers/2605.10922) | [TencentARC/Pixal3D](https://huggingface.co/TencentARC/Pixal3D) | MIT. DINOv3 as above; the NAF upsampler is Apache-2.0 |
| [TRELLIS](api/pipelines/trellis) | text → mesh with a base-colour texture | [Structured 3D Latents for Scalable and Versatile 3D Generation](https://huggingface.co/papers/2412.01506) | [microsoft/TRELLIS-text-xlarge](https://huggingface.co/microsoft/TRELLIS-text-xlarge) | MIT. The mesh extraction is FlexiCubes, Apache-2.0. The Gaussian and radiance-field outputs of the original are not ported |
| [Hunyuan3D 2.1](api/pipelines/hunyuan3d) (shape) | image → mesh | [Hunyuan3D 2.1: From Images to High-Fidelity 3D Assets with Production-Ready PBR Material](https://huggingface.co/papers/2506.15442) | [tencent/Hunyuan3D-2.1](https://huggingface.co/tencent/Hunyuan3D-2.1) | Tencent Hunyuan 3D 2.1 community licence; does not apply in the EU, the UK and South Korea |
| [Hunyuan3D 2.0, 2mini, 2mv](api/pipelines/hunyuan3d) (shape; fast and turbo variants) | image (2mv: several views) → mesh | [Hunyuan3D 2.0: Scaling Diffusion Models for High Resolution Textured 3D Assets Generation](https://huggingface.co/papers/2501.12202) | [tencent/Hunyuan3D-2](https://huggingface.co/tencent/Hunyuan3D-2), [-2mini](https://huggingface.co/tencent/Hunyuan3D-2mini), [-2mv](https://huggingface.co/tencent/Hunyuan3D-2mv) | Tencent Hunyuan 3D 2.0 community licence; does not apply in the EU, the UK and South Korea |
| [IDOL](api/pipelines/idol) | image → 3D Gaussians | — | [speridlabs/idol](https://huggingface.co/speridlabs/idol) | Apache-2.0. DINOv3 as above; the FLUX.2 VAE (from FLUX.2-klein) is Apache-2.0 |
| [TriFlow](api/pipelines/triflow) | mesh → mesh with artist-like triangle topology | [TriFlow: Generating Artist-Like 3D Mesh Topology via Nearest-Vertex Vector Fields](https://huggingface.co/papers/2606.20131) | [lihcxr/TriFlow](https://huggingface.co/lihcxr/TriFlow) | ADPNCL v1.0, non-commercial |

[BiRefNet](api/models/birefnet) ([paper](https://huggingface.co/papers/2401.03407), MIT) is supported as the optional `background_remover` component of the image-to-3D pipelines.

The weights are the original authors'. Pipelines load them from converted copies in the `sculptors-community` organisation on the Hub, or from a folder you convert yourself with a script in `scripts/`. The converted copies of the models with non-commercial or regional licences are private for now; convert those yourself. See [Loading pipelines](using/loading).

## Where to go next

| I want to | Read |
|---|---|
| Generate my first mesh | [Quickstart](quicktour) |
| Know which model to use and how to prepare the image | [Image-to-3D](using/image_to_3d) |
| Change the number of steps, the guidance or the resolution | [Controlling generation](using/controlling_generation) |
| Get the same result twice | [Reproducibility](using/reproducibility) |
| Export, re-export with other settings, or read intermediate results | [Outputs and export](using/outputs_and_export) |
| Run on a GPU with little memory | [Reduce memory usage](optimization/memory) |
| Understand why the library is built this way | [Philosophy](conceptual/philosophy) |
| Port another model | [How to add a model](conceptual/contribution) |
