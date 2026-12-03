# BiRefNet

BiRefNet segments the foreground of an image at high resolution. It was proposed in *Bilateral Reference for High-Resolution Dichotomous Image Segmentation* and released at [ZhengPeng7/BiRefNet](https://github.com/ZhengPeng7/BiRefNet) under the MIT licence.

In sculptors it is a background remover: the optional `background_remover` component of the image-to-3D pipelines, which gives an image without an alpha channel its object mask.

```python
import sculptors as sc

pipe.background_remover = sc.BiRefNet.from_pretrained("ZhengPeng7/BiRefNet").to("cuda")
mesh = pipe(image=PIL.Image.open("photo.jpg")).meshes[0]
```

It can also be used on its own:

```python
remover = sc.BiRefNet.from_pretrained("ZhengPeng7/BiRefNet")
tensor, _ = sc.ImageProcessor.to_tensor(image)            # (3, H, W) in [0, 1]
mask = remover.predict_masks([tensor])[0]                 # (H, W) in [0, 1]
```

## What differs from the original

- **The original weight file loads as it is,** without running the repository's remote code. No conversion is needed.
- **No torchvision.** The deformable convolution is written with `grid_sample`, so the model runs on every device.
- **Only the released configuration is ported:** the Swin-L backbone at 1024 pixels, 220 million parameters. The HR, matting and lite checkpoints are not supported.

The port matches the original network to 1e-5 relative on five images, with every mask pixel equal.

## The background remover contract

A background remover is any object with one method:

```
predict_masks(images: list of (3, H, W) float tensors in [0, 1]) -> list of (H, W) float masks in [0, 1]
```

[`BackgroundRemoverMixin`] implements it on top of a network that returns foreground logits, handling the resize and the normalisation.

## BiRefNet

[[autodoc]] BiRefNet
    - forward
    - predict_masks

## BackgroundRemoverMixin

[[autodoc]] BackgroundRemoverMixin
    - predict_masks
