# BiRefNet

BiRefNet was proposed in [Bilateral Reference for High-Resolution Dichotomous Image Segmentation](https://huggingface.co/papers/2401.03407) by Peng Zheng, Dehong Gao, Deng-Ping Fan, Li Liu, Jorma Laaksonen, Wanli Ouyang and Nicu Sebe.

The abstract from the paper is:

*We introduce a novel bilateral reference framework (BiRefNet) for high-resolution dichotomous image segmentation (DIS). It comprises two essential components: the localization module (LM) and the reconstruction module (RM) with our proposed bilateral reference (BiRef). The LM aids in object localization using global semantic information. Within the RM, we utilize BiRef for the reconstruction process, where hierarchical patches of images provide the source reference and gradient maps serve as the target reference. These components collaborate to generate the final predicted maps. We also introduce auxiliary gradient supervision to enhance focus on regions with finer details. Furthermore, we outline practical training strategies tailored for DIS to improve map quality and training process. To validate the general applicability of our approach, we conduct extensive experiments on four tasks to evince that BiRefNet exhibits remarkable performance, outperforming task-specific cutting-edge methods across all benchmarks. Our codes are available at https://github.com/ZhengPeng7/BiRefNet.*

The original code is at [ZhengPeng7/BiRefNet](https://github.com/ZhengPeng7/BiRefNet) and the weights at [ZhengPeng7/BiRefNet](https://huggingface.co/ZhengPeng7/BiRefNet), both under the MIT licence.

## Overview

BiRefNet segments the foreground of an image at high resolution. In sculptors it is a background remover: the optional `background_remover` component of the image-to-3D pipelines, which gives an image without an alpha channel its object mask.

```py
import PIL.Image
import sculptors as sc

pipe.background_remover = sc.BiRefNet.from_pretrained("ZhengPeng7/BiRefNet").to("cuda")
mesh = pipe(image=PIL.Image.open("photo.jpg")).meshes[0]
```

It can also be used on its own:

```py
remover = sc.BiRefNet.from_pretrained("ZhengPeng7/BiRefNet")

rgb, _ = sc.ImageProcessor.to_tensor(PIL.Image.open("photo.jpg"))   # (3, H, W) in [0, 1]
mask = remover.predict_masks([rgb])[0]                               # (H, W) in [0, 1]
```

> [!TIP]
> BiRefNet replaces RMBG-1.4, the background remover the original TripoSG uses, whose licence does not allow commercial use.

## Differences from the original

- **The original weight file loads as it is,** without running the repository's remote code and without conversion.
- **No torchvision.** The deformable convolution is written with `grid_sample`, so the model runs on every device.
- **Only the released general model is ported:** the Swin-L backbone trained at 1024 pixels, with 220 million parameters and a 0.4 GB download. The high-resolution, matting and lite checkpoints are not supported.

## Results against the original

On five images, on the CPU and on an Apple GPU: the network matches the original to 1e-5 relative (2e-6 is typical on the CPU), with every mask pixel equal. Masks computed from an image file agree with the original's usage example at over 99.5% intersection over union.

## The background remover contract

A background remover is any object with one method:

```py
def predict_masks(images):
    """images: list of (3, H, W) float tensors in [0, 1] -> list of (H, W) float masks in [0, 1]"""
```

[`BackgroundRemoverMixin`] implements it on top of a network that returns foreground logits, handling the resize and the normalisation, so that a port only writes the network.

## BiRefNet

[[autodoc]] BiRefNet
    - forward
    - predict_masks

## BackgroundRemoverMixin

[[autodoc]] BackgroundRemoverMixin
    - predict_masks
