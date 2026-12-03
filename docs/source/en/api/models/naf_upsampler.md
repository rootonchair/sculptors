# NAFUpsampler

NAF upsamples the patch features of a vision model, guided by the image. [Pixal3D](../pipelines/pixal3d) uses it to read DINOv3 features at a finer resolution than the 16-pixel patches. It is a port of the model released at [valeoai/NAF](https://github.com/valeoai/NAF) (Apache-2.0).

Each output pixel attends to the 9×9 patches around the one it falls in. The queries and keys are computed from the image alone, so the same weights serve any feature extractor.

## What differs from the original

- **No compiled extension.** The original runs the neighbourhood attention through NATTEN. Here it is gathers and a softmax in plain PyTorch.
- **Evaluated at chosen pixels.** [`~NAFUpsampler.upsample_at`] returns the upsampled features at given pixels without building the whole map, which is all Pixal3D needs: a 1024^2 map of 1024 channels would take 4 GB.

The port agrees with the original within 4e-7 on five images.

```python
import sculptors as sc

naf = sc.NAFUpsampler.from_pretrained(folder, subfolder="feature_upsampler")
fine = naf(image, features, size=(512, 512))              # image (1, 3, H, W) in [0, 1]; features (1, C, h, w)
```

## NAFUpsampler

[[autodoc]] NAFUpsampler
    - forward
    - upsample_at
    - queries_and_keys
    - attend
