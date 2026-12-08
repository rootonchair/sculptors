# Loading pipelines

A pipeline is loaded from a folder that holds one subfolder per component and an index file naming them. This guide covers loading a whole pipeline, loading parts of one, where the weights come from, and saving.

## Load a pipeline

[`Pipeline.from_pretrained`] takes a local folder or a repository id. Called on [`Pipeline`], it reads the pipeline class from the index, so you do not need to know it.

```py
import torch
import sculptors as sc

pipe = sc.Pipeline.from_pretrained("VAST-AI/TripoSG")
print(type(pipe).__name__)
# TripoSGPipeline
```

The pipeline is returned on the CPU with every model in evaluation mode. Move it with [`~Pipeline.to`], or use [`~Pipeline.enable_model_cpu_offload`] when its models do not fit on the accelerator together.

```py
pipe.to("cuda")
```

`dtype` sets the precision of the models:

| `dtype` | Effect |
|---|---|
| `"auto"` (default) | The precision the authors run the model in: each model in the precision its config records, the image encoder in the one the pipeline's index records, and float32 where nothing is recorded |
| `None`, `torch.float32` | float32 everywhere |
| `torch.float16`, `torch.bfloat16` | every model is cast with [`ModelMixin.cast`] |

| Model | What `"auto"` gives |
|---|---|
| TripoSG | float16 for every model, the image encoder included |
| TRELLIS.2, Pixal3D | the blocks of the flow transformers in bfloat16 and of the decoders in float16, the layers around them and the image encoder in float32 |
| TRELLIS (text) | the blocks of the two flow transformers and of the mesh decoder in float16, the layers around them and the text encoder in float32 |

> [!WARNING]
> The default is half precision, which is meant for a GPU. On a CPU, pass `dtype=torch.float32`. This differs from 🤗 Diffusers, where the default is float32.

See [Speed and precision](../optimization/speed).

## Where the weights come from

sculptors does not host converted weights yet. The ids in this documentation are those of the original authors' repositories, and each has a converter registered in `sculptors.convert`.

When [`~Pipeline.from_pretrained`] is given such an id, it:

1. downloads the original files into the 🤗 Hub cache;
2. writes a folder in the sculptors layout under `~/.cache/sculptors/<org>--<name>`, with a config per model and the weight files linked or copied in;
3. loads that folder. Later loads skip the first two steps.

| Original repository | Converter | Notes |
|---|---|---|
| `VAST-AI/TripoSG` | `sculptors.convert.triposg.convert_triposg` | The repository is already in a 🤗 Diffusers layout; folders are renamed |
| `microsoft/TRELLIS.2-4B` | `sculptors.convert.trellis2.convert_trellis2` | Also fetches the DINOv3 encoder the original names |
| `TencentARC/Pixal3D` | `sculptors.convert.pixal3d.convert_pixal3d` | Also fetches DINOv3, and the NAF checkpoint from its GitHub release |
| `microsoft/TRELLIS-text-xlarge` | `sculptors.convert.trellis.convert_trellis_text` | Also fetches the decoders from `microsoft/TRELLIS-image-large` and the CLIP text encoder; needs `transformers` |

Set `SCULPTORS_CACHE` to change where converted folders are written.

### Convert from a local copy

On a machine without access to the Hub, call the converter yourself with the path of a local copy of the original repository, then load the folder it returns.

```py
from sculptors.convert.pixal3d import convert_pixal3d

folder = convert_pixal3d("/models/pixal3d", output_dir="/models/pixal3d-sculptors", naf_checkpoint="/models/naf_release.pth")
pipe = sc.Pipeline.from_pretrained(folder)
```

## The pipeline folder

A converted or saved pipeline looks like this:

```
TRELLIS.2-4B/
├── sculptors_index.json
├── processor/preprocessor_config.json
├── image_encoder/            # a transformers model, in its own format
├── structure_flow/           # config.json + model.safetensors
├── structure_decoder/
├── shape_flow_512/
├── shape_flow_1024/
├── shape_decoder/
├── texture_flow_512/
├── texture_flow_1024/
├── texture_decoder/
└── scheduler/scheduler_config.json
```

`sculptors_index.json` plays the role of `model_index.json` in 🤗 Diffusers. It names the pipeline class and, for each component, the library and class that load it:

```json
{
  "_class_name": "Trellis2Pipeline",
  "_sculptors_version": "0.1.0.dev0",
  "components": {
    "processor": ["sculptors", "Trellis2ImageProcessor"],
    "image_encoder": ["transformers", "DINOv3ViTModel"],
    "structure_flow": ["sculptors", "Trellis2FlowTransformer"],
    "scheduler": ["sculptors", "FlowMatchEulerScheduler"],
    "background_remover": null
  }
}
```

- A component may come from `sculptors`, `transformers` or `diffusers`, and from no other library: the index is downloaded data and must not be able to import arbitrary modules.
- `null` marks an optional component the folder does not ship.
- A third item names another repository to load the component from: `["transformers", "DINOv3ViTModel", "facebook/dinov3-vitl16-pretrain-lvd1689m"]`. This is for weights a repository may not redistribute, such as a gated encoder. Only models can be linked this way, and only their safetensors weights are read.

## Replace or share a component

Any component passed to [`~Pipeline.from_pretrained`] by name is used as it is and not loaded. This is how two pipelines share a model, and how an optional component is added.

```py
remover = sc.BiRefNet.from_pretrained("ZhengPeng7/BiRefNet")

triposg = sc.Pipeline.from_pretrained("VAST-AI/TripoSG", background_remover=remover)
trellis = sc.Pipeline.from_pretrained("microsoft/TRELLIS.2-4B", background_remover=remover)
```

A component can also be set on a loaded pipeline, since components are plain attributes:

```py
pipe.background_remover = remover
pipe.scheduler = sc.FlowMatchHeunScheduler.from_config(pipe.scheduler.config)
```

[`Pipeline.components`] gives all of them as a dict, to build another pipeline from the same objects.

## Load part of a pipeline

Called on a specific pipeline class, [`~Pipeline.from_pretrained`] loads only the components that class declares. For a single model, use the model class with `subfolder`:

```py
flow = sc.Trellis2FlowTransformer.from_pretrained(folder, subfolder="shape_flow_1024")
decoder = sc.Trellis2SparseDecoder.from_pretrained(folder, subfolder="shape_decoder")
```

Here `folder` is a converted pipeline folder, such as `~/.cache/sculptors/microsoft--TRELLIS.2-4B`.

## Save a pipeline

[`~Pipeline.save_pretrained`] writes every component to its folder and writes the index.

```py
pipe.save_pretrained("my-pipeline")
pipe = sc.Pipeline.from_pretrained("my-pipeline")
```

Saving into a folder that already holds a pipeline merges the two indexes, so pipelines that share components can live in one folder.

## Hub arguments

`revision`, `cache_dir`, `token`, `local_files_only` and `force_download` are passed to the Hub download, as in 🤗 Diffusers. With `local_files_only=True` nothing is fetched and a missing file is an error.
