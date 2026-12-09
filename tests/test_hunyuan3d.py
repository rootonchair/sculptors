"""Hunyuan3D 2.1 shape with tiny configurations and random weights: the transformer, the VAE, the processor, the pipeline."""

import numpy as np
import pytest
import PIL.Image
import torch
import torch.nn.functional as F

import sculptors as sc
import sculptors.testing as st
from sculptors.models.transformers.transformer_hunyuan3d import _MoEBlock, _split_heads


def test_head_split_mixes_parts_as_the_original():
    """The original concatenates q, k, v, views the result as (heads, 3 * head_dim) and splits it: head h of "q" is
    channels [3hd, 3hd + d) of the concatenation."""
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 5, 4 * 6) for _ in range(3))
    sq, sk, sv = _split_heads([q, k, v], heads=4)
    cat = torch.cat([q, k, v], -1)
    for h in range(4):
        base = h * 3 * 6
        assert torch.equal(sq[:, :, h], cat[..., base:base + 6])
        assert torch.equal(sk[:, :, h], cat[..., base + 6:base + 12])
        assert torch.equal(sv[:, :, h], cat[..., base + 12:base + 18])


def test_mixture_of_experts_matches_a_dense_reference():
    torch.manual_seed(0)
    moe = _MoEBlock(16, num_experts=4, top_k=2).eval()
    x = torch.randn(3, 7, 16)
    with torch.no_grad():
        out = moe(x)
        flat = x.reshape(-1, 16)
        scores = F.linear(flat, moe.gate.weight).softmax(-1)
        weight, index = torch.topk(scores, 2, dim=-1)
        expected = torch.stack([sum(weight[i, j] * moe.experts[int(index[i, j])](flat[i]) for j in range(2))
                                for i in range(flat.shape[0])]).view_as(x) + moe.shared_experts(x)
    assert torch.allclose(out, expected, atol=1e-5)


def tiny_transformer(**kw):
    config = dict(input_size=8, in_channels=4, hidden_size=32, context_dim=12, depth=5, num_heads=4, num_moe_layers=2,
                  num_experts=3, moe_top_k=2)
    return sc.Hunyuan3DTransformer(**{**config, **kw}).eval()


def test_transformer_skips_moe_and_shapes():
    torch.manual_seed(0)
    model = tiny_transformer()
    blocks = model.blocks
    assert [b.skip_linear is not None for b in blocks] == [False, False, False, True, True]  # layer > depth // 2
    assert [b.use_moe for b in blocks] == [False, False, False, True, True]  # the last num_moe_layers
    x, cond = torch.randn(2, 8, 4), torch.randn(2, 6, 12)
    with torch.no_grad():
        out = model(x, torch.tensor([0.1, 0.9]), cond).sample
        assert out.shape == x.shape
        # each sample is processed on its own
        alone = model(x[1:], torch.tensor([0.9]), cond[1:]).sample
    assert torch.allclose(alone, out[1:], atol=1e-5)


def tiny_vae():
    return sc.Hunyuan3DShapeVAE(num_latents=8, embed_dim=4, width=32, heads=4, num_decoder_layers=2).eval()


def test_vae_queries_in_chunks():
    torch.manual_seed(0)
    vae = tiny_vae()
    latents, points = torch.randn(1, 8, 4), torch.rand(1, 50, 3) * 2 - 1
    with torch.no_grad():
        tokens = vae.decode_latents(latents)
        whole = vae.query(tokens, points, chunk_size=1000)
        assert whole.shape == (1, 50) and whole.dtype == torch.float32
        assert torch.allclose(vae.query(tokens, points, chunk_size=7), whole, atol=1e-6)
        assert torch.allclose(vae(latents, points).sample, whole)


def rgba_disc(size=64, radius=10, centre=(20, 30)):
    yy, xx = np.mgrid[:size, :size]
    alpha = (((yy - centre[0]) ** 2 + (xx - centre[1]) ** 2) <= radius ** 2).astype(np.uint8) * 255
    rgb = np.zeros((size, size, 3), np.uint8)
    rgb[..., 0] = 200
    return PIL.Image.fromarray(np.dstack([rgb, alpha]), "RGBA")


def test_image_processor_recentres_on_white():
    proc = sc.Hunyuan3DImageProcessor(size=32, encoder_size=28)
    out = proc(images=[rgba_disc()], return_tensors="pt")
    pixels = out.images[0]
    assert pixels.shape == (3, 32, 32) and float(pixels.min()) >= 0 and float(pixels.max()) <= 1
    assert torch.allclose(pixels[:, 0, 0], torch.ones(3))  # white background
    centre = pixels[:, 16, 16]
    assert centre[0] > 0.7 and centre[1] < 0.1  # the red object, recentred
    enc = proc.encoder_input(out.images, torch.float32)
    assert enc.shape == (1, 3, 28, 28) and torch.equal(out.pixel_values, enc)  # pixel_values is the encoder's input
    assert proc(images=[rgba_disc()], dtype=torch.float16).pixel_values.dtype == torch.float16


def tiny_pipeline():
    torch.manual_seed(0)
    return sc.Hunyuan3DPipeline(
        image_processor=sc.Hunyuan3DImageProcessor(size=32, encoder_size=32),
        image_encoder=st.PatchImageEncoder(image_size=32, patch_size=8, dim=12, depth=1, num_heads=4),
        transformer=tiny_transformer(), vae=tiny_vae(), scheduler=sc.FlowMatchEulerScheduler(timestep_scale=1000.0))


def test_pipeline_call(tmp_path):
    pipe = tiny_pipeline()
    run = lambda **kw: pipe(rgba_disc(), num_inference_steps=3, **kw)  # noqa: E731
    latent = run(output_type="latent", generator=torch.Generator().manual_seed(0)).latents
    assert latent.shape == (1, 8, 4)
    again = run(output_type="latent", generator=torch.Generator().manual_seed(0)).latents
    assert torch.equal(latent, again)
    noise = torch.randn(1, 8, 4)
    assert torch.equal(run(output_type="latent", latents=noise, generator=torch.Generator().manual_seed(1)).latents,
                       run(output_type="latent", latents=noise, generator=torch.Generator().manual_seed(2)).latents)
    steps = []
    run(output_type="latent", callback_on_step_end=lambda p, s, i, t, d: steps.append((s, i)))
    assert steps == [("shape", 0), ("shape", 1), ("shape", 2)]
    grids = run(output_type="sdf", resolution=16).sdfs
    assert len(grids) == 1 and grids[0].resolution == 17
    pipe.save_pretrained(str(tmp_path / "pipe"))
    loaded = sc.Pipeline.from_pretrained(str(tmp_path / "pipe"))
    assert isinstance(loaded, sc.Hunyuan3DPipeline)


# -- Hunyuan3D 2.0 -----------------------------------------------------------------------------------------------
def tiny_transformer2(**kw):
    config = dict(in_channels=4, context_in_dim=12, hidden_size=32, num_heads=4, depth=2, depth_single_blocks=2)
    return sc.Hunyuan3D2Transformer(**{**config, **kw}).eval()


def test_transformer2_shapes_guidance_and_batch_independence():
    torch.manual_seed(0)
    model = tiny_transformer2(guidance_embed=True)
    x, cond = torch.randn(2, 8, 4), torch.randn(2, 6, 12)
    with torch.no_grad():
        out = model(x, torch.tensor([0.1, 0.9]), cond, guidance=torch.tensor([5.0, 5.0])).sample
        assert out.shape == x.shape
        alone = model(x[1:], torch.tensor([0.9]), cond[1:], guidance=torch.tensor([5.0])).sample
        other = model(x, torch.tensor([0.1, 0.9]), cond, guidance=torch.tensor([2.0, 2.0])).sample
    assert torch.allclose(alone, out[1:], atol=1e-5) and not torch.allclose(other, out)
    with pytest.raises(ValueError, match="guidance"):  # a distilled model needs guidance
        model(x, torch.tensor([0.1, 0.9]), cond)


def test_turbo_vae_queries():
    torch.manual_seed(0)
    vae = sc.Hunyuan3DShapeVAE(num_latents=8, embed_dim=4, width=32, heads=4, num_decoder_layers=1, geo_decoder_mlp_expand_ratio=1,
                               geo_decoder_ln_post=False, geo_decoder_downsample_ratio=2).eval()
    assert vae.geo_decoder.query_proj.out_features == 16 and vae.geo_decoder.latents_proj is not None
    with torch.no_grad():
        logits = vae(torch.randn(1, 8, 4), torch.rand(1, 20, 3)).sample
    assert logits.shape == (1, 20)


def test_consistency_schedule():
    s = sc.FlowMatchConsistencyScheduler(pcm_timesteps=100)
    levels = s.data_levels(5)
    assert levels.shape == (6,) and float(levels[0]) == 0 and float(levels[-1]) == 1 and bool((levels.diff() > 0).all())
    s.set_timesteps(5)
    x = torch.zeros(3)
    for t in s.timesteps:
        x = s.step(-torch.ones(3), t, x).prev_sample  # velocity noise - x0 = -1: x moves to the data at 1
    assert torch.allclose(x, torch.ones(3))


def tiny_pipeline2(turbo=False, cls=None):
    torch.manual_seed(0)
    scheduler = sc.FlowMatchConsistencyScheduler(pcm_timesteps=100) if turbo else sc.FlowMatchEulerScheduler(timestep_scale=1000.0)
    return (cls or sc.Hunyuan3D2Pipeline)(
        image_processor=sc.Hunyuan3DImageProcessor(size=32, encoder_size=32),
        image_encoder=st.PatchImageEncoder(image_size=32, patch_size=8, dim=12, depth=1, num_heads=4),
        transformer=tiny_transformer2(guidance_embed=turbo), vae=tiny_vae(), scheduler=scheduler)


def test_pipeline2_variants(tmp_path):
    for turbo in (False, True):
        pipe = tiny_pipeline2(turbo)
        steps = []
        latent = pipe(rgba_disc(), output_type="latent", generator=torch.Generator().manual_seed(0),
                      callback_on_step_end=lambda p, s, i, t, d, seen=steps: seen.append(i)).latents
        assert latent.shape == (1, 8, 4) and len(steps) == (5 if turbo else 50)
        grids = pipe(rgba_disc(), num_inference_steps=3, output_type="sdf", resolution=16).sdfs
        assert len(grids) == 1
    pipe.save_pretrained(str(tmp_path / "pipe"))
    loaded = sc.Pipeline.from_pretrained(str(tmp_path / "pipe"))
    assert isinstance(loaded, sc.Hunyuan3D2Pipeline) and isinstance(loaded.scheduler, sc.FlowMatchConsistencyScheduler)


def test_multiview_pipeline_adds_view_embeddings():
    from sculptors.pipelines.hunyuan3d.pipeline_hunyuan3d2 import view_embedding

    pipe = tiny_pipeline2(cls=sc.Hunyuan3D2MVPipeline)
    views = {"back": rgba_disc(centre=(30, 30)), "front": rgba_disc()}
    tokens = pipe.encode_image(views)
    single = pipe.encode_views([views["front"], views["back"]])
    table = view_embedding(12)
    n = single.shape[1]
    assert tokens.shape == (1, 2 * n, 12)
    assert torch.allclose(tokens[0, :n], single[0] + table[0]) and torch.allclose(tokens[0, n:], single[1] + table[2])  # front first
    latent = pipe(views, num_inference_steps=2, output_type="latent").latents
    assert latent.shape == (1, 8, 4)
    with pytest.raises(TypeError, match="views"):  # 2mv takes views
        pipe(rgba_disc(), num_inference_steps=2, output_type="latent")


def test_task_wrapper_opens_the_paths_of_views(tmp_path):
    pipe = tiny_pipeline2(cls=sc.Hunyuan3D2MVPipeline)
    rgba_disc().save(tmp_path / "front.png")
    rgba_disc(centre=(30, 30)).save(tmp_path / "back.png")
    to_3d = sc.pipeline("image-to-3d", pipe)
    mesh = to_3d({"front": str(tmp_path / "front.png"), "back": str(tmp_path / "back.png")}, num_inference_steps=2, resolution=16)
    assert isinstance(mesh, sc.Mesh)
