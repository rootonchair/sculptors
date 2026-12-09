"""BiRefNet with a tiny configuration and random weights: structure, contract and its deformable convolution."""

import numpy as np
import PIL.Image
import pytest
import torch

import sculptors as sc
import sculptors.testing as st
from sculptors.models.matting.matting_birefnet import _DeformableConv2d

from test_triposg import tiny_triposg


def tiny_birefnet():
    torch.manual_seed(0)
    return sc.BiRefNet(input_size=64, embed_dim=16, depths=(2, 2, 2, 2), num_heads=(2, 2, 4, 4), window_size=4).eval()


def test_forward_and_predict_masks():
    model = tiny_birefnet()
    with torch.no_grad():
        assert model(torch.randn(2, 3, 64, 64)).logits.shape == (2, 1, 64, 64)
        assert model(torch.randn(1, 3, 96, 64)).logits.shape == (1, 1, 96, 64)  # any multiple of 32, and windows that need padding
    with pytest.raises(ValueError):
        model(torch.randn(1, 3, 70, 64))
    masks = model.predict_masks([torch.rand(3, 50, 80), torch.rand(3, 200, 120)])
    assert [tuple(m.shape) for m in masks] == [(50, 80), (200, 120)]
    assert all(0 <= float(m.min()) and float(m.max()) <= 1 for m in masks)


def test_save_and_load(tmp_path):
    model = tiny_birefnet()
    model.save_pretrained(str(tmp_path))
    loaded = sc.BiRefNet.from_pretrained(str(tmp_path))
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        assert torch.equal(model(x).logits, loaded(x).logits)
    assert loaded.input_size == 64


def test_deformable_conv_matches_torchvision():
    ops = pytest.importorskip("torchvision.ops")
    torch.manual_seed(0)
    for kernel in (1, 3, 7):
        conv = _DeformableConv2d(6, 5, kernel)
        torch.nn.init.normal_(conv.offset_conv.weight, std=0.3)  # offsets of a few pixels, some leaving the map
        x = torch.randn(2, 6, 11, 9)
        with torch.no_grad():
            ref = ops.deform_conv2d(x, conv.offset_conv(x), conv.regular_conv.weight, padding=kernel // 2,
                                    mask=2 * torch.sigmoid(conv.modulator_conv(x)))
            assert torch.allclose(conv(x), ref, atol=1e-5)


def test_deformable_conv_with_zero_offsets_is_a_convolution():
    conv = _DeformableConv2d(4, 3, 3)
    for m in (conv.offset_conv, conv.modulator_conv):
        torch.nn.init.zeros_(m.weight)
        torch.nn.init.zeros_(m.bias)
    x = torch.randn(1, 4, 8, 8)
    with torch.no_grad():  # modulator is 2 * sigmoid(0) = 1
        assert torch.allclose(conv(x), conv.regular_conv(x), atol=1e-5)


def test_triposg_uses_the_remover_for_images_without_a_mask():
    pipe = tiny_triposg()
    pipe.background_remover = tiny_birefnet()
    calls = []
    original = pipe.background_remover.predict_masks
    # A mask covering the left half, whatever the network says.
    pipe.background_remover.predict_masks = lambda images: calls.append(len(images)) or [
        (torch.arange(m.shape[1])[None] < m.shape[1] // 2).float().expand_as(m) for m in original(images)]
    rgb = PIL.Image.fromarray((np.random.default_rng(0).random((40, 48, 3)) * 255).astype(np.uint8))
    opaque = rgb.convert("RGBA")
    cutout = np.asarray(opaque).copy()
    cutout[:, 30:, 3] = 0
    with st.CaptureLogger() as logs:
        pipe(image=[rgb, opaque, PIL.Image.fromarray(cutout)], num_inference_steps=1, num_tokens=8, output_type="latent")
    assert calls == [2]  # the RGB image and the fully opaque one; the real cut-out keeps its alpha
    assert "no usable alpha" not in logs.out  # every image had a mask
