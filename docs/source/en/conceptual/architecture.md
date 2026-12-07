# Class structure

The library has five kinds of objects, and each kind has one base class. The diagrams on this page show which class inherits from which, and what each base class defines. They follow the layout of 🤗 Diffusers and 🤗 Transformers; see [Philosophy](philosophy) for the reasons.

## The base classes

Everything that can be built from its `__init__` arguments is a [`ConfigMixin`]: models, schedulers and processors. A pipeline is not one. It holds components, and its `sculptors_index.json` names them.

```mermaid
classDiagram
    direction TB
    class ConfigMixin {
        config
        config_name
        from_pretrained()
        save_pretrained()
        from_config()
    }
    class ModelMixin {
        config.json + model.safetensors
        cast()
        torso_dtype
    }
    class SchedulerMixin {
        scheduler_config.json
        set_timesteps()
        step()
        scale_noise()
    }
    class ProcessorMixin {
        preprocessor_config.json
        \_\_call\_\_()
        preprocess()
    }
    class Pipeline {
        sculptors_index.json
        components
        from_pretrained()
        save_pretrained()
        to()
        enable_model_cpu_offload()
    }
    ConfigMixin <|-- ModelMixin
    ConfigMixin <|-- ProcessorMixin
    ConfigMixin <|-- FlowMatchEulerScheduler
    SchedulerMixin <|-- FlowMatchEulerScheduler
    Pipeline o-- ModelMixin : models
    Pipeline o-- SchedulerMixin : scheduler
    Pipeline o-- ProcessorMixin : processor
```

`ModelMixin` is also a `torch.nn.Module`. `SchedulerMixin` defines the interface only; a scheduler lists `ConfigMixin` next to it, as in 🤗 Diffusers: `class FlowMatchEulerScheduler(SchedulerMixin, ConfigMixin)`.

## Pipelines

There is one class per task, and its `__call__` defines the call of the task. A pipeline inherits from the class of its task and overrides `__call__` with its own; no call logic is shared. See [Tasks and the call contract](tasks).

```mermaid
classDiagram
    direction LR
    class Pipeline {
        task
        output_types
    }
    class ImageTo3DPipeline {
        task = "image-to-3d"
        \_\_call\_\_(image, output_type, face_count, return_dict)
    }
    class TextTo3DPipeline {
        task = "text-to-3d"
        \_\_call\_\_(prompt, output_type, face_count, return_dict)
    }
    class MeshToMeshPipeline {
        task = "mesh-to-mesh"
        \_\_call\_\_(mesh, face_count, return_dict)
    }
    class MeshTexturingPipeline {
        task = "mesh-texturing"
        \_\_call\_\_(mesh, image, output_type, texture_size, return_dict)
    }
    Pipeline <|-- ImageTo3DPipeline
    Pipeline <|-- TextTo3DPipeline
    Pipeline <|-- MeshToMeshPipeline
    Pipeline <|-- MeshTexturingPipeline
    class ImageConditionMixin {
        remove_background()
        encode_image()
    }
    ImageTo3DPipeline <|-- TripoSGPipeline
    ImageTo3DPipeline <|-- Trellis2Pipeline
    ImageConditionMixin <|-- TripoSGPipeline
    ImageConditionMixin <|-- Trellis2Pipeline
    Trellis2Pipeline <|-- Pixal3DPipeline
    ImageTo3DPipeline <|-- ImageToCleanAssetPipeline
    MeshToMeshPipeline <|-- ClassicalRetopologyPipeline
```

`ImageConditionMixin` holds the two helpers the image-conditioned pipelines share, background removal and image encoding; it has no part in the call. No pipeline implements `text-to-3d` or, among the supported models, `mesh-texturing` yet.

## Models, schedulers and processors

```mermaid
classDiagram
    direction LR
    ModelMixin <|-- TripoSGTransformer
    ModelMixin <|-- TripoSGVAE
    ModelMixin <|-- Trellis2FlowTransformer
    ModelMixin <|-- Trellis2StructureDecoder
    ModelMixin <|-- Trellis2SparseDecoder
    ModelMixin <|-- NAFUpsampler
    ModelMixin <|-- BiRefNet
    BackgroundRemoverMixin <|-- BiRefNet
    class BackgroundRemoverMixin {
        predict_masks()
    }
```

```mermaid
classDiagram
    direction TB
    SchedulerMixin <|-- FlowMatchEulerScheduler
    ConfigMixin <|-- FlowMatchEulerScheduler
    FlowMatchEulerScheduler <|-- FlowMatchHeunScheduler
    ProcessorMixin <|-- ImageProcessor
    ProcessorMixin <|-- MeshProcessor
    ImageProcessor <|-- TripoSGImageProcessor
    ImageProcessor <|-- Trellis2ImageProcessor
```

The image encoders, DINOv2 and DINOv3, are 🤗 Transformers models and are not in these diagrams.

## Outputs

Every call that returns something structured returns a [`BaseOutput`], and takes `return_dict=False` to return a plain tuple instead. The outputs of the pipelines:

```mermaid
classDiagram
    direction LR
    class BaseOutput {
        to_tuple()
    }
    class ImageTo3DOutput {
        meshes
        latents
    }
    class TextTo3DOutput {
        meshes
        latents
    }
    class MeshOutput {
        meshes
        reports
    }
    class TripoSGOutput {
        sdfs
    }
    class Trellis2Output {
        raw_meshes
        voxel_coords
        voxel_attrs
        resolutions
        postprocess()
    }
    BaseOutput <|-- ImageTo3DOutput
    BaseOutput <|-- TextTo3DOutput
    BaseOutput <|-- MeshOutput
    ImageTo3DOutput <|-- TripoSGOutput
    ImageTo3DOutput <|-- Trellis2Output
    Trellis2Output <|-- Pixal3DOutput
```

The outputs of the models and of the schedulers:

```mermaid
classDiagram
    direction LR
    class BaseOutput {
        to_tuple()
    }
    class SchedulerOutput {
        prev_sample
    }
    class TransformerOutput {
        sample
    }
    class EncoderOutput {
        latents
    }
    class DecoderOutput {
        sample
    }
    class SparseDecoderOutput {
        sample
        subdivisions
    }
    class UpsamplerOutput {
        sample
    }
    class SegmentationOutput {
        logits
    }
    BaseOutput <|-- SchedulerOutput
    BaseOutput <|-- TransformerOutput
    BaseOutput <|-- EncoderOutput
    BaseOutput <|-- DecoderOutput
    BaseOutput <|-- SparseDecoderOutput
    BaseOutput <|-- UpsamplerOutput
    BaseOutput <|-- SegmentationOutput
```
