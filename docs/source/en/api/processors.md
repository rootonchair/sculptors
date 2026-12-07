# Processors

A processor turns raw inputs into the tensors a model was trained on. It holds a config and no weights, and it is the `processor` component of a pipeline.

For images that means finding the object, cropping to it, putting it on the background the model expects, resizing and normalising. Each model's processor reproduces its original preprocessing exactly, because small differences there change the result.

| Processor | Used by | What it does |
|---|---|---|
| [`TripoSGImageProcessor`] | TripoSG | Object on white, padded square crop, bicubic resize to 256, centre crop to 224 |
| [`Trellis2ImageProcessor`] | TRELLIS.2, Pixal3D | Object on black, square crop, Lanczos resize to 512 or 1024 |
| [`MeshProcessor`] | TripoSG, as `mesh_processor`; any mesh on its own | `preprocess`: mesh to a sparse signed distance band in the unit cube. `postprocess`: close a mesh and reduce it to a face budget |
| [`Trellis2MeshProcessor`] | TRELLIS.2, Pixal3D, as `mesh_processor` | `postprocess`: the decoders' raw output to a finished, textured mesh |
| [`ImageProcessor`] | base class | The generic steps |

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

## MeshProcessor

[[autodoc]] MeshProcessor
    - preprocess
    - postprocess

## Trellis2MeshProcessor

[[autodoc]] Trellis2MeshProcessor
    - postprocess

## BatchFeature

[[autodoc]] BatchFeature
    - to
