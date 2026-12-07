# TripoSGTransformer

The flow transformer introduced in [TripoSG: High-Fidelity 3D Shape Synthesis using Large-Scale Rectified Flow Models](https://huggingface.co/papers/2502.06608). It is the denoiser of the [TripoSG pipeline](../pipelines/triposg).

It is a DiT over a set of latent tokens. The image enters through cross-attention to DINOv2 tokens, and the timestep as one extra token in front of the latents. The first half of the blocks feed the second half through long skip connections.

The model is a port of `TripoSGDiTModel` from [VAST-AI-Research/TripoSG](https://github.com/VAST-AI-Research/TripoSG) (MIT). It predicts data minus noise, which is why the pipeline's scheduler is configured with `prediction="data_minus_noise"`.

```py
import torch
import sculptors as sc

transformer = sc.TripoSGTransformer.from_pretrained(folder, subfolder="transformer", dtype=torch.float16).to("cuda")

latents = torch.randn(1, 2048, 64, device="cuda", dtype=torch.float16)
image_tokens = torch.randn(1, 257, 1024, device="cuda", dtype=torch.float16)
prediction = transformer(latents, torch.tensor(500.0, device="cuda"), image_tokens).sample
prediction.shape
# torch.Size([1, 2048, 64])
```

## TripoSGTransformer

[[autodoc]] TripoSGTransformer
    - forward
