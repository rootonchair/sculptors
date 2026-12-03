# TripoSGTransformer

The flow transformer of [TripoSG](../pipelines/triposg): a DiT over a set of latent tokens with long skip connections, conditioned on DINOv2 image tokens through cross-attention. It predicts the flow direction of the tokens at a timestep.

It is a port of `TripoSGDiTModel` from [VAST-AI-Research/TripoSG](https://github.com/VAST-AI-Research/TripoSG) (MIT).

```python
import sculptors as sc

transformer = sc.TripoSGTransformer.from_pretrained(folder, subfolder="transformer")
```

## TripoSGTransformer

[[autodoc]] TripoSGTransformer
    - forward
