"""IDOL with tiny configurations and random weights: the models, the processor, the Gaussians, the pipeline."""

import numpy as np
import PIL.Image
import torch

import sculptors as sc
import sculptors.testing as st
from sculptors.models.autoencoders.autoencoder_idol import systematic_sample
from sculptors.pipelines.idol.pipeline_idol import IdolPipeline, decode_camera

REP = {"num_gaussians": 4, "lr": {"_xyz": 1.0, "_features_dc": 1.0, "_opacity": 1.0, "_scaling": 1.0, "_rotation": 0.1},
       "perturbe_size": 1.5, "3d_filter_kernel_size": 0.0009, "scaling_bias": 0.004, "opacity_bias": 0.1}


def tiny_transformer():
    return sc.IdolTransformer(q_token_length=12, in_channels=4, cam_channels=5, model_channels=48, cond_channels=12,
                              cond2_channels=32, num_blocks=2, num_refiner_blocks=2, num_heads=4, num_head_channels=12,
                              mlp_ratio=2).eval()


def test_transformer_shapes_and_batch_independence():
    torch.manual_seed(0)
    model = tiny_transformer()
    x, cam = torch.randn(2, 12, 4), torch.randn(2, 1, 5)
    tokens, vae_tokens = torch.randn(2, 7, 12), torch.randn(2, 7, 32)
    t = torch.tensor([900.0, 100.0])
    with torch.no_grad():
        out = model(x, cam, t, tokens, vae_tokens)
        assert out.sample.shape == x.shape and out.camera.shape == cam.shape
        alone = model(x[1:], cam[1:], t[1:], tokens[1:], vae_tokens[1:])
    assert torch.allclose(alone.sample, out.sample[1:], atol=1e-5)
    model.cast(torch.float16)  # the blocks' linear layers only
    assert model.torso_dtype == torch.float16 and model.input_layer.weight.dtype == torch.float32
    assert model.repo_layers[0].gate_map.weight.dtype == torch.float32


def test_systematic_sample_keeps_the_counts():
    torch.manual_seed(0)
    probs = torch.rand(3, 5, 8).softmax(-1)
    probs[0, 0] = 0  # a row of zeros counts as uniform
    counts = torch.randint(0, 40, (3, 5))
    split = systematic_sample(probs, counts, torch.Generator().manual_seed(0))
    assert split.shape == (3, 5, 8) and torch.equal(split.sum(-1), counts) and int(split.min()) >= 0
    one = systematic_sample(torch.tensor([[0.0, 1.0, 0.0]]), torch.tensor([7]))
    assert one.tolist() == [[0, 7, 0]]


def tiny_decoders():
    octree = sc.IdolOctreeDecoder(model_channels=32, cond_channels=4, num_blocks=1, num_heads=4).eval()
    gaussian = sc.IdolGaussianDecoder(model_channels=32, cond_channels=4, num_blocks=1, num_heads=4, representation_config=REP).eval()
    return octree, gaussian


def test_octree_sampling_and_gaussians():
    torch.manual_seed(0)
    octree, decoder = tiny_decoders()
    latents = torch.randn(2, 12, 4)
    with torch.no_grad():
        anchors = octree.sample(latents, 50, level=3, generator=torch.Generator().manual_seed(0))
        assert anchors.shape == (2, 50, 3) and float(anchors.min()) >= 0 and float(anchors.max()) <= 1
        again = octree.sample(latents, 50, level=3, generator=torch.Generator().manual_seed(0))
        assert torch.equal(anchors, again)
        features = decoder(anchors, latents).sample
        assert features.shape == (2, 50, 15 * 4)
        g = decoder.to_gaussians(anchors, features)
    assert len(g) == 2 and g[0]["xyz"].shape == (200, 3) and g[0]["rotation"].shape == (200, 4)
    assert torch.allclose(g[0]["rotation"].norm(dim=-1), torch.ones(200), atol=1e-5)
    assert float(g[0]["scaling"].min()) >= 0.0009 and float(g[0]["opacity"].max()) <= 1


def test_gaussians_transform_and_ply(tmp_path):
    torch.manual_seed(0)
    g = sc.Gaussians(torch.randn(5, 3), torch.randn(5, 3), torch.rand(5, 3) + 0.01,
                     torch.nn.functional.normalize(torch.randn(5, 4), dim=-1), torch.rand(5))
    h = g.transform(((1, 0, 0), (0, 0, 1), (0, -1, 0)), scale=2.0)
    assert torch.allclose(h.xyz[:, 1], 2 * g.xyz[:, 2]) and torch.allclose(h.scaling, 2 * g.scaling)
    path = sc.export_to_ply(g, str(tmp_path / "g.ply"))
    data = open(path, "rb").read()
    header, body = data.split(b"end_header\n")
    assert b"element vertex 5" in header and b"property float rot_3" in header and len(body) == 5 * 17 * 4
    rows = np.frombuffer(body, dtype="<f4").reshape(5, 17)
    assert np.allclose(rows[:, 0], g.xyz[:, 0].numpy()) and np.allclose(rows[:, 1], -g.xyz[:, 1].numpy())  # y down in the file
    assert np.allclose(rows[:, 10:13], np.log(g.scaling.numpy()), atol=1e-6)


def test_decode_camera():
    cam = decode_camera(torch.tensor([0.0, 1.0, 0.0, 0.5, 0.4]))
    assert abs(cam["yaw"]) < 1e-6 and abs(cam["pitch"]) < 1e-6 and abs(cam["radius"] - 2.0) < 1e-6
    assert decode_camera(torch.tensor([1.0, 0.0, 0.0, 0.0, 0.4]))["radius"] == 1000.0  # orthographic


def rgba_disc(size=64, radius=10, centre=(20, 30)):
    yy, xx = np.mgrid[:size, :size]
    alpha = (((yy - centre[0]) ** 2 + (xx - centre[1]) ** 2) <= radius ** 2).astype(np.uint8) * 255
    rgb = np.zeros((size, size, 3), np.uint8)
    rgb[..., 0] = 200
    return PIL.Image.fromarray(np.dstack([rgb, alpha]), "RGBA")


def test_image_processor_crops_on_black():
    proc = sc.IdolImageProcessor(size=32)
    out = proc(images=[rgba_disc()], return_tensors="pt")
    pixels = out.images[0]
    assert pixels.shape == (3, 32, 32)
    assert torch.equal(pixels[:, 0, 0], torch.zeros(3))  # black background
    assert pixels[0, 16, 16] > 0.7 and pixels[1, 16, 16] < 0.1  # the object, centred
    wide = proc(images=[rgba_disc()], crop_margin=1.7).images[0]
    assert torch.equal(out.pixel_values, proc.encoder_input(out.images, torch.float32))  # the DINOv3 input
    assert (wide[0] > 0.5).sum() < (pixels[0] > 0.5).sum()  # a wider crop leaves the object smaller


def tiny_pipeline():
    torch.manual_seed(0)
    vae = sc.AutoencoderKLFlux2Encoder(latent_channels=8, block_out_channels=(8, 8, 8, 8), norm_num_groups=4).eval()
    return IdolPipeline(
        image_processor=sc.IdolImageProcessor(size=64),
        image_encoder=st.PatchImageEncoder(image_size=64, patch_size=8, dim=12, depth=1, num_heads=4),
        vae=vae, transformer=tiny_transformer(), octree_decoder=tiny_decoders()[0], gaussian_decoder=tiny_decoders()[1],
        scheduler=sc.FlowMatchEulerScheduler(shift=3.0, timestep_scale=1000.0))


def test_pipeline_call(tmp_path):
    pipe = tiny_pipeline()
    run = lambda image=None, **kw: pipe(rgba_disc() if image is None else image, num_inference_steps=3, num_gaussians=64, **kw)  # noqa: E731
    out = run(generator=torch.Generator().manual_seed(0))
    assert isinstance(out, sc.ImageTo3DGSOutput) and len(out.gaussians) == 1 and len(out.cameras) == 1
    g = out.gaussians[0]
    assert isinstance(g, sc.Gaussians) and len(g) == 64 and g.device.type == "cpu"
    assert float(g.xyz.abs().max()) <= 1.0 + 2 * 1.5 * 2  # anchors inside the box, offsets bounded
    assert g.metadata["pipeline"] and sc.export_to_ply(g, str(tmp_path / "g.ply"))
    again = run(generator=torch.Generator().manual_seed(0)).gaussians[0]
    assert torch.equal(g.xyz, again.xyz)
    noise = torch.randn(1, 12, 4)
    a = run(latents=noise, camera_latents=torch.zeros(1, 1, 5), generator=torch.Generator().manual_seed(1), output_type="latent")
    b = run(latents=noise, camera_latents=torch.zeros(1, 1, 5), generator=torch.Generator().manual_seed(1), output_type="latent")
    assert a.latents.shape == (1, 12, 4) and a.gaussians is None
    assert torch.equal(a.latents, b.latents)  # the generator also draws the VAE posterior: the same seed, the same result
    steps = []
    run(output_type="latent", callback_on_step_end=lambda p, s, i, t, d: steps.append((s, i)))
    assert steps == [("sampling", 0), ("sampling", 1), ("sampling", 2)]
    two = run(image=[rgba_disc(), rgba_disc().rotate(90)], generator=[torch.Generator().manual_seed(0), torch.Generator().manual_seed(1)])
    assert len(two.gaussians) == 2
    as_tuple = run(generator=torch.Generator().manual_seed(0), return_dict=False)
    assert torch.equal(as_tuple[0][0].xyz, g.xyz)
    pipe.save_pretrained(str(tmp_path / "pipe"))
    loaded = sc.Pipeline.from_pretrained(str(tmp_path / "pipe"))
    assert isinstance(loaded, IdolPipeline)
    to_3dgs = sc.pipeline("image-to-3dgs", loaded)
    assert isinstance(to_3dgs(rgba_disc(), num_inference_steps=2, num_gaussians=32), sc.Gaussians)


def test_encoder_input_normalises_in_float32_then_casts():
    x = torch.rand(2, 3, 8, 8)
    mean, std = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1), torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
    out = sc.IdolImageProcessor().encoder_input(x, torch.bfloat16)
    assert out.dtype == torch.bfloat16 and torch.equal(out, ((x - mean) / std).to(torch.bfloat16))


def test_latents_by_stage_name():
    pipe = tiny_pipeline()
    noise = torch.randn(1, 12, 4)
    run = lambda latents: pipe(rgba_disc(), num_inference_steps=2, latents=latents, camera_latents=torch.zeros(1, 1, 5),  # noqa: E731
                               generator=torch.Generator().manual_seed(0), output_type="latent").latents
    assert torch.equal(run({"sampling": noise}), run(noise))
