# Processors

A processor turns raw inputs into the tensors a model was trained on. It holds a config and no weights, and is the `processor` component of a pipeline.

For images that means: find the object, crop to it, put it on the background the model expects, resize and normalise. The object mask comes from the image's alpha channel, from the pipeline's background remover, or from `masks=`.

| Processor | Used by | What it does |
|---|---|---|
| [`TripoSGImageProcessor`] | TripoSG | object on a flat background, padded square crop, resize, centre crop |
| [`Trellis2ImageProcessor`] | TRELLIS.2, Pixal3D | object on black, square crop, Lanczos resize. Pixal3D sets `crop_scale=1.1` |
| [`MeshProcessor`] | classical retopology | watertight mesh in the unit cube, as a sparse SDF band |
| [`ImageProcessor`] | base class | the generic image steps |

```python
processor = sc.AutoProcessor.from_pretrained(folder)      # the class is read from the saved config
inputs = processor(images=image, return_tensors="pt")
inputs.pixel_values
```

## AutoProcessor

[[autodoc]] AutoProcessor

## ImageProcessor

[[autodoc]] ImageProcessor
    - preprocess
    - to_tensor

## TripoSGImageProcessor

[[autodoc]] TripoSGImageProcessor

## Trellis2ImageProcessor

[[autodoc]] Trellis2ImageProcessor

## MeshProcessor

[[autodoc]] MeshProcessor
    - preprocess
