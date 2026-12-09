# Processors

A processor turns raw inputs into the tensors a model was trained on. It holds a config and no weights, and it is the `image_processor` component of a pipeline.

For images that means finding the object, cropping to it, putting it on the background the model expects, resizing and normalising. Each model's processor reproduces its original preprocessing exactly, because small differences there change the result.

Every model has an image processor and a mesh processor of its own, as every model has its image processor in 🤗 Transformers:

| Model | Image processor: the `image_processor` component | Mesh processor: `pipe.mesh_processor` |
|---|---|---|
| TripoSG | [`TripoSGImageProcessor`]: object on white, padded square crop, bicubic resize to 256, centre crop to 224 | [`TripoSGMeshProcessor`], an [`SDFMeshProcessor`] |
| TRELLIS.2 | [`Trellis2ImageProcessor`]: object on black, square crop, Lanczos resize to 512 or 1024 | [`Trellis2MeshProcessor`], a [`DualGridMeshProcessor`] |
| Pixal3D | [`Pixal3DImageProcessor`]: as TRELLIS.2, with a crop 10% wider | [`Pixal3DMeshProcessor`], a [`DualGridMeshProcessor`] with Pixal3D's own frame |
| TRELLIS (text) | none: its input is a prompt, and the pipeline holds a tokenizer | [`TrellisMeshProcessor`], a [`FlexiCubesMeshProcessor`] |
| Hunyuan3D 2.1 and 2.0 | [`Hunyuan3DImageProcessor`]: object recentred on white, resized to 512 (1022 for 2mini-turbo), then the DINOv2 input | [`Hunyuan3DMeshProcessor`], an [`SDFMeshProcessor`] |
| IDOL | [`IdolImageProcessor`]: object cropped on black at 1024 | none: the result is [`Gaussians`] |

The image processor is a component, loaded from the pipeline folder. The mesh processor is built by the pipeline, as 🤗 Diffusers builds its `VaeImageProcessor`.

An image processor returns a [`BatchFeature`] whose `pixel_values` is the image encoder's input, ready for the model, as in 🤗 Transformers. When a pipeline also needs the processed image itself, in `[0, 1]` (Pixal3D's feature upsampler, IDOL's VAE), it is under `images`. Hunyuan3D and IDOL compute the encoder's input in the encoder's precision, as their originals do: their `preprocess` takes the encoder's `dtype` and the `device` to compute on.

## Mesh processors by output type

What a mesh processor has to do depends on what the model's decoder outputs, so the work is written once per output type, and a model's mesh processor is a thin subclass of the one for its output:

| Output of the decoder | Mesh processor | `postprocess` | `output_type` | Models |
|---|---|---|---|---|
| A signed distance field on a lattice | [`SDFMeshProcessor`] | Extract the zero level set with surface nets, reduce to `face_count` | `"mesh"`, `"sdf"` | TripoSG |
| A flexible dual grid, with PBR attributes on voxels | [`DualGridMeshProcessor`] | Build the mesh of the dual grid, rebuild it closed, simplify, unwrap, bake | `"mesh"`, `"raw"` | TRELLIS.2, Pixal3D |
| FlexiCubes features on voxels, with a colour per corner | [`FlexiCubesMeshProcessor`] | Extract the mesh with FlexiCubes, simplify, unwrap, bake the vertex colours | `"mesh"`, `"raw"` | TRELLIS |

A pipeline runs its decoder networks and hands their output to `pipe.mesh_processor.postprocess` with the `output_type` of the call. A model with another kind of output, such as the nearest-vertex vector field of TriFlow, gets a mesh processor of that kind.

[`ImageProcessor`] holds the generic image steps. [`MeshProcessor`] is an interface and does no work: how a mesh is extracted, repaired and reduced to a face budget depends on the kind of output, so each class above owns those steps and declares its own `face_count`. Only [`SDFMeshProcessor`] has a `preprocess`, which turns a mesh into a sparse signed distance band; the models of the others take no mesh as input. To repair or simplify a mesh of your own, use `sculptors.geom.watertight` and `sculptors.geom.decimate`.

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

processor = sc.AutoMeshImageProcessor.from_pretrained(folder)       # the class is read from the saved config
inputs = processor(images=PIL.Image.open("cutout.png"))

inputs.pixel_values.shape   # (1, 3, size, size), normalised
inputs.masks.shape          # (1, size, size)
```

All processors inherit from [`BaseProcessor`], as image processors in 🤗 Transformers inherit from `BaseImageProcessor`. A processor implements `preprocess`, which takes one input or a list and returns a [`BatchFeature`], a dict whose entries are also attributes. Calling the processor calls `preprocess`.

[`Trellis2ImageProcessor`] takes `size` in the call, because TRELLIS.2 is conditioned on the image at two sizes. Its [`~Trellis2ImageProcessor.prepare`] returns the cropped image before the resize, to see what the encoder is given.

```py
crop = pipe.image_processor.prepare(image)   # a PIL image: the object on black
```

## AutoMeshImageProcessor

[[autodoc]] AutoMeshImageProcessor
    - from_pretrained

## BaseProcessor

[[autodoc]] BaseProcessor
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

## SDFMeshProcessor

[[autodoc]] SDFMeshProcessor
    - preprocess
    - postprocess

## TripoSGMeshProcessor

[[autodoc]] TripoSGMeshProcessor

## DualGridMeshProcessor

[[autodoc]] DualGridMeshProcessor
    - postprocess
    - dual_grid_to_mesh
    - to_common_frame

## Trellis2MeshProcessor

[[autodoc]] Trellis2MeshProcessor

## Pixal3DMeshProcessor

[[autodoc]] Pixal3DMeshProcessor
    - to_common_frame

## FlexiCubesMeshProcessor

[[autodoc]] FlexiCubesMeshProcessor
    - postprocess
    - flexicubes_to_mesh
    - to_common_frame

## TrellisMeshProcessor

[[autodoc]] TrellisMeshProcessor

## Hunyuan3DImageProcessor

[[autodoc]] Hunyuan3DImageProcessor
    - encoder_input

## IdolImageProcessor

[[autodoc]] IdolImageProcessor
    - resize

## Hunyuan3DMeshProcessor

[[autodoc]] Hunyuan3DMeshProcessor

## TriFlowMeshProcessor

[[autodoc]] TriFlowMeshProcessor
    - preprocess
    - postprocess
    - field_to_mesh

## BatchFeature

[[autodoc]] BatchFeature
    - to
