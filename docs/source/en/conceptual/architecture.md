# Class structure

The library has five kinds of objects, and each kind has one base class. The diagrams on this page show which class inherits from which, and what each base class defines. They follow the layout of 🤗 Diffusers and 🤗 Transformers; see [Philosophy](philosophy) for the reasons.

## The base classes

Everything that can be built from its `__init__` arguments is a [`ConfigMixin`]: models, schedulers and processors. A pipeline is one too, as in 🤗 Diffusers: its `config` names the library and the class of each component it holds, and is stored in `sculptors_index.json`.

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
    ConfigMixin <|-- Pipeline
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
    direction TB
    class Pipeline {
        task
        output_types
    }
    class ImageTo3DPipeline {
        \_\_call\_\_(image, ...)
    }
    class ImageTo3DGSPipeline {
        \_\_call\_\_(image, ...)
    }
    class TextTo3DPipeline {
        \_\_call\_\_(prompt, ...)
    }
    class MeshToMeshPipeline {
        \_\_call\_\_(mesh, ...)
    }
    class MeshTexturingPipeline {
        \_\_call\_\_(mesh, image, ...)
    }
    Pipeline <|-- ImageTo3DPipeline
    Pipeline <|-- ImageTo3DGSPipeline
    Pipeline <|-- TextTo3DPipeline
    Pipeline <|-- MeshToMeshPipeline
    Pipeline <|-- MeshTexturingPipeline
    ImageTo3DPipeline <|-- TripoSGPipeline
    ImageTo3DPipeline <|-- Trellis2Pipeline
    ImageTo3DPipeline <|-- Pixal3DPipeline
    ImageTo3DPipeline <|-- Hunyuan3DPipeline
    ImageTo3DPipeline <|-- Hunyuan3D2Pipeline
    ImageTo3DPipeline <|-- Hunyuan3D2MVPipeline
    ImageTo3DGSPipeline <|-- IdolPipeline
    TextTo3DPipeline <|-- TrellisTextTo3DPipeline
    MeshToMeshPipeline <|-- TriFlowPipeline
```

No pipeline inherits from another pipeline, as in 🤗 Diffusers: `Pixal3DPipeline` shares its stages with `Trellis2Pipeline` by holding a copy of them, marked `# Copied from` and kept identical by `tests/test_copies.py`, and the Hunyuan3D 2.0 pipelines copy what they share with `Hunyuan3DPipeline` the same way. No supported model implements `mesh-texturing` yet; it is exercised by a dummy pipeline in `sculptors.testing`.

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
    Trellis2ImageProcessor <|-- Pixal3DImageProcessor
```

The mesh processors are grouped by what the model's decoder outputs. [`MeshProcessor`] is only their interface: extraction, repair and face reduction differ per kind of output, so the work, `face_count` included, is in the class of the output type, and a model's own class is a thin subclass of it:

```mermaid
classDiagram
    direction TB
    class MeshProcessor {
        postprocess(): the interface, no work
    }
    class SDFMeshProcessor {
        preprocess(): mesh to SDF band
        postprocess(): field to surface, simplify
    }
    class DualGridMeshProcessor {
        postprocess(): dual grid to mesh, rebuild, simplify, unwrap, bake
    }
    class FlexiCubesMeshProcessor {
        postprocess(): FlexiCubes to mesh, simplify, unwrap, bake
    }
    ProcessorMixin <|-- MeshProcessor
    MeshProcessor <|-- SDFMeshProcessor
    MeshProcessor <|-- DualGridMeshProcessor
    MeshProcessor <|-- FlexiCubesMeshProcessor
    SDFMeshProcessor <|-- TripoSGMeshProcessor
    DualGridMeshProcessor <|-- Trellis2MeshProcessor
    Trellis2MeshProcessor <|-- Pixal3DMeshProcessor
    FlexiCubesMeshProcessor <|-- TrellisMeshProcessor
```

The image encoders, DINOv2 and DINOv3, are 🤗 Transformers models and are not in these diagrams.

## Outputs

Every call that returns something structured returns a [`BaseOutput`], and takes `return_dict=False` to return a plain tuple instead. The outputs of the pipelines:

```mermaid
classDiagram
    direction TB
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
    }
    BaseOutput <|-- ImageTo3DOutput
    BaseOutput <|-- TextTo3DOutput
    BaseOutput <|-- MeshOutput
    ImageTo3DOutput <|-- TripoSGOutput
    ImageTo3DOutput <|-- Trellis2Output
    ImageTo3DOutput <|-- Pixal3DOutput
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
