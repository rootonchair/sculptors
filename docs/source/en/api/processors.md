# Processors

A processor turns raw inputs into the tensors a model was trained on. It holds a config and no weights, and it is the `processor` component of a pipeline.

For images that means finding the object, cropping to it, putting it on the background the model expects, resizing and normalising. Each model's processor reproduces its original preprocessing exactly, because small differences there change the result.

| Processor | Used by | What it does |
|---|---|---|
Every model has an image processor and a mesh processor of its own, as every model has its image processor in 🤗 Transformers:

| Model | Image processor: the `processor` component | Mesh processor: `pipe.mesh_processor` |
|---|---|---|
| TripoSG | [`TripoSGImageProcessor`]: object on white, padded square crop, bicubic resize to 256, centre crop to 224 | [`TripoSGMeshProcessor`]: reduce the extracted surface to a face budget |
| TRELLIS.2 | [`Trellis2ImageProcessor`]: object on black, square crop, Lanczos resize to 512 or 1024 | [`Trellis2MeshProcessor`]: the decoders' raw output to a finished, textured mesh |
| Pixal3D | [`Pixal3DImageProcessor`]: as TRELLIS.2, with a crop 10% wider | [`Pixal3DMeshProcessor`]: as TRELLIS.2, from Pixal3D's own frame |

The image processor is a component, loaded from the pipeline folder. The mesh processor is built by the pipeline, as 🤗 Diffusers builds its `VaeImageProcessor`. The base classes [`ImageProcessor`] and [`MeshProcessor`] hold the generic steps; [`MeshProcessor`] works on any mesh on its own: `preprocess` turns a mesh into a sparse signed distance band, and `postprocess` closes a mesh and reduces it to a face budget.

## The object mask

A processor needs to know which pixels are the object. It uses, in order of preference:

1. the `masks` argument of the call, which pipelines fill from their `background_remover` component;
2. the alpha channel of the image;
3. the whole image, with a warning.

`background="none"` in the config ignores every mask.

## Use a processor on its own

```py
import PIL.Image
import sculptors as sc

processor = sc.AutoProcessor.from_pretrained(folder)       # the class is read from the saved config
inputs = processor(images=PIL.Image.open("cutout.png"))

inputs.pixel_values.shape   # (1, 3, size, size), normalised
inputs.masks.shape          # (1, size, size)
```

All processors inherit from [`ProcessorMixin`], as image processors in 🤗 Transformers inherit from `BaseImageProcessor`. A processor implements `preprocess`, which takes one input or a list and returns a [`BatchFeature`], a dict whose entries are also attributes. Calling the processor calls `preprocess`.

[`Trellis2ImageProcessor`] takes `size` in the call, because TRELLIS.2 is conditioned on the image at two sizes. Its [`~Trellis2ImageProcessor.prepare`] returns the cropped image before the resize, to see what the encoder is given.

```py
crop = pipe.processor.prepare(image)   # a PIL image: the object on black
```

## AutoProcessor

[[autodoc]] AutoProcessor
    - from_pretrained

## ProcessorMixin

[[autodoc]] ProcessorMixin
    - __call__
    - preprocess

## ImageProcessor

[[autodoc]] ImageProcessor
    - preprocess
    - to_tensor
    - as_list

## TripoSGImageProcessor

[[autodoc]] TripoSGImageProcessor
    - preprocess

## Trellis2ImageProcessor

[[autodoc]] Trellis2ImageProcessor
    - preprocess
    - prepare

## Pixal3DImageProcessor

[[autodoc]] Pixal3DImageProcessor

## MeshProcessor

[[autodoc]] MeshProcessor
    - preprocess
    - postprocess

## TripoSGMeshProcessor

[[autodoc]] TripoSGMeshProcessor

## Trellis2MeshProcessor

[[autodoc]] Trellis2MeshProcessor
    - postprocess
    - to_common_frame

## Pixal3DMeshProcessor

[[autodoc]] Pixal3DMeshProcessor
    - to_common_frame

## BatchFeature

[[autodoc]] BatchFeature
    - to
