# NAFUpsampler

NAF was proposed in [NAF: Zero-Shot Feature Upsampling via Neighborhood Attention Filtering](https://huggingface.co/papers/2511.18452) by Loick Chambon, Paul Couairon, Eloi Zablocki, Alexandre Boulch, Nicolas Thome and Matthieu Cord.

The abstract from the paper is:

*Vision Foundation Models (VFMs) extract spatially downsampled representations, posing challenges for pixel-level tasks. Existing upsampling approaches face a fundamental trade-off: classical filters are fast and broadly applicable but rely on fixed forms, while modern upsamplers achieve superior accuracy through learnable, VFM-specific forms at the cost of retraining for each VFM. We introduce Neighborhood Attention Filtering (NAF), which bridges this gap by learning adaptive spatial-and-content weights through Cross-Scale Neighborhood Attention and Rotary Position Embeddings (RoPE), guided solely by the high-resolution input image. NAF operates zero-shot: it upsamples features from any VFM without retraining, making it the first VFM-agnostic architecture to outperform VFM-specific upsamplers and achieve state-of-the-art performance across multiple downstream tasks. It maintains high efficiency, scaling to 2K feature maps and reconstructing intermediate-resolution maps at 18 FPS. Beyond feature upsampling, NAF demonstrates strong performance on image restoration, highlighting its versatility. Code and checkpoints are available at https://github.com/valeoai/NAF.*

The original code and checkpoint are at [valeoai/NAF](https://github.com/valeoai/NAF), under the Apache-2.0 licence.

## Overview

NAF upsamples the patch features of a vision model, guided by the image. The [Pixal3D pipeline](../pipelines/pixal3d) uses it as its `feature_upsampler`, to read DINOv3 features at a finer resolution than the 16-pixel patches.

Each output pixel attends to the 9×9 patches centred on the one it falls in. The queries and keys are computed from the image alone, so the same weights serve any feature extractor.

```py
import sculptors as sc

naf = sc.NAFUpsampler.from_pretrained(folder, subfolder="feature_upsampler")
fine = naf(image, features, size=(512, 512)).sample   # image (1, 3, H, W) in [0, 1]; features (1, C, h, w)
```

## Differences from the original

- **No compiled extension.** The original runs the neighbourhood attention through NATTEN. Here it is gathers and a softmax in plain PyTorch. Near a border the window of patches is shifted inside the map, as NATTEN does.
- **Evaluation at chosen pixels.** [`~NAFUpsampler.upsample_at`] returns the upsampled features at given pixels without building the whole map. Pixal3D needs the features only where its voxels project, and a 1024^2 map of 1024 channels would take 4 GB.

```py
queries, keys = naf.queries_and_keys(image, features.shape[-2:], (1024, 1024))   # once per image
values = naf.attend(queries, keys, features, pixels, (1024, 1024))               # (num_pixels, C)
```

The port agrees with the original within 4e-7 on five images. `tests/test_pixal3d.py` checks the rule for the windows against a direct implementation of neighbourhood attention.

## NAFUpsampler

[[autodoc]] NAFUpsampler
    - forward
    - upsample_at
    - queries_and_keys
    - attend
