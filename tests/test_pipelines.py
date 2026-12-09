"""End-to-end layer: pipelines load, run, save and produce valid, exportable files."""

import base64
import io
import json
import threading
import urllib.error
import urllib.request

import numpy as np
import PIL.Image
import pytest
import torch

import sculptors as sc
import sculptors.testing as st
from sculptors import Mesh
from sculptors.schedulers import FlowMatchEulerScheduler, FlowMatchHeunScheduler
from sculptors.serve import make_server

STEPS = dict(num_inference_steps=3)


# -- schedulers ----------------------------------------------------------------
@pytest.mark.parametrize("cls,steps,tol", [(FlowMatchEulerScheduler, 200, 2e-2), (FlowMatchHeunScheduler, 20, 2e-3)])
def test_schedulers_integrate_known_ode(cls, steps, tol):
    """dx/dt = x has the solution x(0) = x(1) / e; Heun must be far more accurate per model call."""
    scheduler = cls()
    scheduler.set_timesteps(steps)
    x = torch.ones(3)
    for t in scheduler.timesteps:
        x = scheduler.step(x.clone(), t, x).prev_sample
    assert torch.allclose(x, torch.full((3,), float(np.exp(-1))), atol=tol)


def test_scheduler_schedule_and_config(tmp_path):
    s = FlowMatchEulerScheduler(shift=3.0)
    s.set_timesteps(10)
    assert s.sigmas[0] == 1 and s.sigmas[-1] == 0 and len(s.timesteps) == 10
    assert (s.sigmas[:-1] > s.sigmas[1:]).all()
    s.save_pretrained(str(tmp_path))
    assert FlowMatchEulerScheduler.from_pretrained(str(tmp_path)).config == {"shift": 3.0, "timestep_scale": 1.0, "prediction": "velocity"}
    h = FlowMatchHeunScheduler()
    h.set_timesteps(10)
    assert len(h.timesteps) == 19  # two model calls per step except the last
    noise, data = torch.randn(4), torch.randn(4)
    assert torch.allclose(s.scale_noise(data, 1.0, noise), noise) and torch.allclose(s.scale_noise(data, 0.0, noise), data)


def test_guidance():
    cond, uncond = torch.randn(2, 8), torch.randn(2, 8)
    assert torch.allclose(sc.classifier_free_guidance(cond, uncond, 1.0), cond, atol=1e-6)
    out = sc.classifier_free_guidance(cond, uncond, 5.0, rescale=1.0)
    assert torch.allclose(out.std(-1), cond.std(-1), atol=1e-5)


# -- processors -----------------------------------------------------------------
def test_image_processor_alpha_crop():
    arr = np.zeros((40, 80, 4), np.uint8)
    arr[10:30, 50:70] = (255, 255, 255, 255)  # white square, off-centre
    proc = sc.ImageProcessor(size=32, crop_padding=0.0)
    out = proc(images=PIL.Image.fromarray(arr, "RGBA"), return_tensors="pt")
    assert out.pixel_values.shape == (1, 3, 32, 32)
    assert out.masks.mean() > 0.9  # the object now fills the frame
    assert out.pixel_values.mean() > 0.8
    rgb = proc(images=[PIL.Image.new("RGB", (64, 48), "red")] * 2)
    assert rgb.pixel_values.shape == (2, 3, 32, 32) and rgb.masks.min() == 1
    red = PIL.Image.new("RGB", (16, 16), "red")
    assert proc(images=red, masks=torch.zeros(16, 16)).masks.max() == 0  # an explicit mask is used
    assert proc(images=PIL.Image.fromarray(arr, "RGBA"), masks=torch.ones(40, 80)).masks.min() == 1  # and beats alpha
    assert sc.ImageProcessor(size=32, background="none")(images=red, masks=torch.zeros(16, 16)).masks.min() == 1
    with pytest.raises(ValueError):
        proc(images=[red, red], masks=[None])


def test_mesh_processor(sphere):
    proc = sc.SDFMeshProcessor(resolution=48)
    moved = sphere.transformed(10.0, [5.0, 0.0, 0.0])
    inputs = proc(meshes=moved, return_tensors="pt")
    assert isinstance(inputs.sdf, sc.SparseTensor) and inputs.sdf.feats.shape[1] == 1 and inputs.sdf.resolution == 48
    mesh = inputs.transform.undo(sc.geom.extract_surface(inputs.sdf_grids[0]))
    assert torch.allclose(mesh.bounds, moved.bounds, atol=0.35)  # back at the original scale and place
    batch = proc(meshes=[sphere, moved])
    assert batch.sdf.batch_size == 2 and len(batch.transform) == 2


def test_auto_processor(tiny_repo, tmp_path):
    assert isinstance(sc.AutoMeshImageProcessor.from_pretrained(tiny_repo), sc.ImageProcessor)
    sc.SDFMeshProcessor(resolution=64).save_pretrained(str(tmp_path))
    proc = sc.AutoMeshImageProcessor.from_pretrained(str(tmp_path))
    assert isinstance(proc, sc.SDFMeshProcessor) and proc.config["resolution"] == 64


# -- models ---------------------------------------------------------------------
def test_model_save_load_variant_dtype(tmp_path):
    model = st.SparseSDFVAE(latent_channels=4, channels=16, num_levels=1)
    model.save_pretrained(str(tmp_path / "repo" / "shape_vae"))
    loaded = st.SparseSDFVAE.from_pretrained(str(tmp_path / "repo"), subfolder="shape_vae", dtype=torch.float64)
    assert loaded.dtype == torch.float64 and loaded.num_levels == 1 and not loaded.training
    for a, b in zip(model.parameters(), loaded.parameters()):
        assert torch.equal(a.double(), b)
    with pytest.raises(FileNotFoundError):
        st.SparseSDFVAE.from_pretrained(str(tmp_path / "repo"), subfolder="shape_vae", variant="fp16")
    (tmp_path / "repo" / "shape_vae" / "model.safetensors").rename(tmp_path / "repo" / "shape_vae" / "model.fp16.safetensors")
    assert st.SparseSDFVAE.from_pretrained(str(tmp_path / "repo"), subfolder="shape_vae", variant="fp16").num_levels == 1


def test_sdf_vae_roundtrip_shapes(sphere):
    inputs = sc.SDFMeshProcessor(resolution=32)(meshes=sphere)
    vae = st.SparseSDFVAE(latent_channels=4, channels=16, num_levels=2).eval()
    latent, logvar = vae.encode(inputs.sdf)
    assert latent.resolution == 8 and latent.feats.shape[1] == 4 and logvar.feats.shape == latent.feats.shape
    recon = vae.decode(latent, reference=inputs.sdf).sample
    assert recon.resolution == 32
    assert torch.equal(torch.unique(recon.coords, dim=0), torch.unique(inputs.sdf.coords, dim=0))  # same band
    assert vae.decode(latent).sample.feats.shape[0] == len(latent) * 64


# -- pipelines ------------------------------------------------------------------
def test_one_call_generation(tiny_pipe, image, gen, tmp_path):
    mesh = tiny_pipe(image=image, generator=gen, texture_size=64, resolution=16, **STEPS).meshes[0]
    assert isinstance(mesh, Mesh) and mesh.uvs is not None
    assert mesh.material.base_color.shape == (64, 64, 3) and mesh.material.roughness.shape == (64, 64, 1)
    assert 0 <= float(mesh.material.base_color.min()) and float(mesh.material.base_color.max()) <= 1
    assert mesh.metadata["pipeline"] == "SparseFlowTexturePipeline"
    assert sc.load_mesh(sc.export_to_glb(mesh, str(tmp_path / "a.glb"))).num_faces == mesh.num_faces
    assert tiny_pipe(image=image, generator=gen, texture=False, **STEPS).meshes[0].material is None


def test_generator_reproducibility_and_tuple(tiny_pipe, image):
    shape = tiny_pipe.shape_pipeline
    run = lambda seed: shape(image=image, generator=torch.Generator().manual_seed(seed), **STEPS).meshes[0]
    a, b, c = run(0), run(0), run(1)
    assert torch.equal(a.vertices, b.vertices) and a.vertices.shape != c.vertices.shape or not torch.equal(a.vertices, c.vertices)
    out = shape(image=image, generator=torch.Generator().manual_seed(0), return_dict=False, **STEPS)
    assert isinstance(out, tuple) and torch.equal(out[0][0].vertices, a.vertices)
    with pytest.raises(ValueError):
        shape(image=image, output_type="nope")


def test_output_types_and_callback(tiny_pipe, image, gen):
    shape = tiny_pipe.shape_pipeline
    seen = []

    def callback(pipe, stage, step, timestep, kwargs):
        seen.append((stage, step))
        return {"latents": kwargs["latents"]}

    latents = shape(image=image, generator=gen, output_type="latent", callback_on_step_end=callback, **STEPS).latents
    assert isinstance(latents, sc.SparseTensor) and latents.feats.shape[1] == 4
    assert seen == [("structure", i) for i in range(3)] + [("shape", i) for i in range(3)]
    sdfs = shape(image=image, generator=torch.Generator().manual_seed(0), output_type="sdf", **STEPS).sdfs
    assert isinstance(sdfs[0], sc.SDFGrid) and sdfs[0].is_sparse and sdfs[0].resolution == 24


def test_batch_of_images(tiny_pipe, image, gen):
    meshes = tiny_pipe.shape_pipeline(image=[image, image.rotate(90)], generator=gen, **STEPS).meshes
    assert len(meshes) == 2 and all(isinstance(m, Mesh) for m in meshes)


def test_from_pretrained_roundtrip(tiny_pipe, tiny_repo, image):
    index = json.load(open(f"{tiny_repo}/sculptors_index.json"))
    assert index["_class_name"] == "SparseFlowPipeline" and index["components"]["scheduler"] == ["sculptors", "FlowMatchEulerScheduler"]
    assert index["components"]["background_remover"] is None and pipe_has_no_remover(tiny_repo)
    pipe = sc.Pipeline.from_pretrained(tiny_repo)
    assert isinstance(pipe, st.SparseFlowPipeline)
    run = lambda p: p.shape_pipeline(image=image, generator=torch.Generator().manual_seed(0), **STEPS).meshes[0]
    assert torch.equal(run(pipe).vertices, run(tiny_pipe).vertices)
    assert list(pipe.components) == st.SparseFlowPipeline._get_signature_keys()[0]  # the arguments of __init__


def test_stage_pipelines_load_only_their_components(tiny_repo, image, gen, sphere):
    shape = st.SparseFlowShapePipeline.from_pretrained(tiny_repo)
    tex = st.SparseFlowTexturePipeline.from_pretrained(tiny_repo, image_encoder=shape.image_encoder)
    assert not hasattr(shape, "texture_transformer") and not hasattr(tex, "shape_vae")
    assert tex.image_encoder is shape.image_encoder  # shared, not reloaded
    low = sc.geom.decimate(sphere, 500)
    mesh = tex(mesh=low, image=image, generator=gen, texture_size=64, resolution=16, **STEPS).meshes[0]
    assert mesh.num_faces == low.num_faces and mesh.material.metallic.shape == (64, 64, 1)
    with pytest.raises(TypeError):
        st.SparseFlowShapePipeline.from_pretrained(tiny_repo, not_a_component=1)
    with pytest.raises(ValueError):
        tex(mesh=[sphere, sphere], image=image, **STEPS)


def test_missing_component_and_bad_repo(tiny_repo, tmp_path):
    shape = st.SparseFlowShapePipeline.from_pretrained(tiny_repo)
    shape.save_pretrained(str(tmp_path / "shape_only"))
    with pytest.raises(ValueError, match="texture_transformer"):
        st.SparseFlowTexturePipeline.from_pretrained(str(tmp_path / "shape_only"))
    with pytest.raises(FileNotFoundError):
        sc.Pipeline.from_pretrained(str(tmp_path))


def test_dtype_and_offload(tiny_repo, image):
    pipe = sc.Pipeline.from_pretrained(tiny_repo, dtype=torch.float64)
    assert pipe.dtype == torch.float64
    pipe.enable_model_cpu_offload("cpu")
    assert pipe.device.type == "cpu" and pipe.shape_pipeline._offload_device is not None
    mesh = pipe.shape_pipeline(image=image, generator=torch.Generator().manual_seed(0), **STEPS).meshes[0]
    assert mesh.vertices.dtype == torch.float32
    pipe.to("cpu")
    assert pipe._offload_device is None


def test_sdf_mesh_processor_reduces_and_rebuilds_a_mesh_only_when_asked(sphere):
    proc = sc.SDFMeshProcessor(resolution=64)
    moved = sphere.transformed(4.0, [1.0, 2.0, 3.0])
    low, reports = proc.postprocess(moved, face_count=600, return_reports=True)
    assert isinstance(low, Mesh) and reports[0]["face_count"] == low.num_faces <= 612
    assert not reports[0]["remeshed"] and reports[0]["watertight"]
    assert torch.allclose(low.bounds, moved.bounds, atol=0.05)  # scale and position kept
    half = Mesh(sphere.vertices, sphere.faces[sphere.vertices[sphere.faces][:, :, 0].mean(1) > 0]).compact()
    same, reports = proc.postprocess(half, return_reports=True)  # an open mesh is left open: nothing was asked for
    assert same is half and not reports[0]["remeshed"] and not reports[0]["watertight"]
    _, reports = proc.postprocess(half, face_count=600, return_reports=True)
    assert not reports[0]["remeshed"] and not reports[0]["watertight"]
    _, reports = proc.postprocess(half, face_count=600, remesh=True, return_reports=True)
    assert reports[0]["remeshed"] and reports[0]["watertight"]
    assert sc.geom.is_watertight(sc.geom.fill_holes(half))  # closing boundary loops is a geometry function
    textured = Mesh(sphere.vertices, sphere.faces, material=sc.Material(base_color=torch.rand(4, 4, 3)), metadata={"from": "test"})
    with st.CaptureLogger() as logs:
        both = proc.postprocess([textured, sphere], face_count=600)  # a list in, a list out
    assert "no material" in logs.out
    assert len(both) == 2 and both[0].material is None and both[0].metadata["from"] == "test"
    assert both[0].metadata["target_face_count"] == 600 and both[0].metadata["remeshed"] is False


def test_task_one_liner(tiny_repo, tiny_pipe, sphere, image, tmp_path):
    retopo = sc.pipeline("mesh-to-mesh", model=st.RemeshPipeline())
    assert sc.pipeline("mesh-retopology", model=st.RemeshPipeline()).task == "mesh-to-mesh"  # the earlier name
    with pytest.raises(ValueError, match="no default checkpoint"):
        sc.pipeline("mesh-to-mesh")
    path = sc.export_to_ply(sphere, str(tmp_path / "s.ply"))
    assert retopo(path, face_count=400).num_faces <= 408  # path in, Mesh out
    to3d = sc.pipeline("image-to-3d", model=tiny_repo)
    image.convert("RGBA").save(tmp_path / "i.png")
    from sculptors.pipelines.task import _open_image

    assert _open_image(str(tmp_path / "i.png")).mode == "RGBA"  # the alpha channel is kept: it is the object mask
    result = to3d(str(tmp_path / "i.png"), texture_size=32, resolution=16, **STEPS)
    assert isinstance(result, Mesh) and result.material is not None
    assert len(to3d([image, image], texture=False, **STEPS)) == 2
    with pytest.raises(ValueError, match="not a mesh-to-mesh"):
        sc.pipeline("mesh-to-mesh", model=to3d.pipe)
    with pytest.raises(ValueError, match="no default checkpoint"):
        sc.pipeline("image-to-3d")
    with pytest.raises(ValueError):
        sc.pipeline("text-to-3d")


def pipe_has_no_remover(repo):
    return sc.Pipeline.from_pretrained(repo).background_remover is None


def test_background_remover_component(image, tmp_path):
    from sculptors.testing import tiny_sparseflow_pipeline

    pipe = tiny_sparseflow_pipeline(background_remover=True)
    pipe.save_pretrained(str(tmp_path))
    index = json.load(open(tmp_path / "sculptors_index.json"))
    assert index["components"]["background_remover"] == ["sculptors", "PatchMattingModel"]
    shape = st.SparseFlowShapePipeline.from_pretrained(str(tmp_path))
    assert isinstance(shape.background_remover, st.PatchMattingModel) and shape.background_remover in shape._modules()

    calls = []
    original = shape.background_remover.predict_masks
    shape.background_remover.predict_masks = lambda images: calls.append(len(images)) or original(images)
    rgba = image.convert("RGBA")
    rgba.putpixel((0, 0), (0, 0, 0, 0))  # a cut-out: an alpha channel that is opaque everywhere counts as none
    masks = shape.remove_background([image, rgba, image])
    assert calls == [2]  # only the images without alpha go through the model, in one batch
    assert masks[1] is None and masks[0].shape == (64, 64) and 0 <= float(masks[0].min()) <= float(masks[0].max()) <= 1
    shape.enable_model_cpu_offload("cpu")
    assert shape(image=image, generator=torch.Generator().manual_seed(0), **STEPS).meshes
    assert calls == [2, 1]

    # Any object with predict_masks can be passed in, and the component can be dropped at load time.
    custom = st.SparseFlowShapePipeline.from_pretrained(str(tmp_path), background_remover=shape.background_remover)
    assert custom.background_remover is shape.background_remover


def test_transformers_image_encoder_component(tiny_pipe, image, tmp_path):
    """DINO is a pipeline component loaded from transformers, recorded as [library, class] in the index."""
    import transformers
    config = transformers.Dinov2Config(hidden_size=48, num_hidden_layers=1, num_attention_heads=4, image_size=32, patch_size=8)
    torch.manual_seed(0)
    dino = transformers.Dinov2Model(config).eval()
    shape = st.SparseFlowShapePipeline(**{**tiny_pipe.shape_pipeline.components, "image_encoder": dino})
    run = lambda p: p(image=image, generator=torch.Generator().manual_seed(0), **STEPS).meshes[0]
    before = run(shape)
    shape.save_pretrained(str(tmp_path))
    index = json.load(open(tmp_path / "sculptors_index.json"))
    assert index["components"]["image_encoder"] == ["transformers", "Dinov2Model"]
    loaded = st.SparseFlowShapePipeline.from_pretrained(str(tmp_path))
    assert isinstance(loaded.image_encoder, transformers.Dinov2Model) and not loaded.image_encoder.training
    assert torch.equal(run(loaded).vertices, before.vertices)
    assert st.SparseFlowShapePipeline.from_pretrained(str(tmp_path), dtype=torch.float64).image_encoder.dtype == torch.float64


def test_component_from_another_repo(tiny_pipe, image, tmp_path):
    """An index entry with a third item loads that component from the repo it names, not from this one."""
    import shutil

    import transformers
    config = transformers.Dinov2Config(hidden_size=48, num_hidden_layers=1, num_attention_heads=4, image_size=32, patch_size=8)
    torch.manual_seed(0)
    dino = transformers.Dinov2Model(config).eval()
    shape = st.SparseFlowShapePipeline(**{**tiny_pipe.shape_pipeline.components, "image_encoder": dino})
    run = lambda p: p(image=image, generator=torch.Generator().manual_seed(0), **STEPS).meshes[0]
    repo, encoder = tmp_path / "repo", tmp_path / "encoder"
    shape.save_pretrained(str(repo))
    shutil.move(repo / "image_encoder", encoder)
    path = repo / "sculptors_index.json"
    index = json.load(open(path))
    index["components"]["image_encoder"] = ["transformers", "Dinov2Model", str(encoder)]
    path.write_text(json.dumps(index))
    loaded = st.SparseFlowShapePipeline.from_pretrained(str(repo))
    assert isinstance(loaded.image_encoder, transformers.Dinov2Model) and not loaded.image_encoder.training
    assert torch.equal(run(loaded).vertices, run(shape).vertices)
    index["components"]["scheduler"] = ["sculptors", "FlowMatchEulerScheduler", str(encoder)]
    path.write_text(json.dumps(index))
    with pytest.raises(ValueError, match="only models"):
        st.SparseFlowShapePipeline.from_pretrained(str(repo))


def test_index_rejects_unknown_library(tiny_repo, tmp_path):
    import shutil

    shutil.copytree(tiny_repo, tmp_path / "repo")
    path = tmp_path / "repo" / "sculptors_index.json"
    index = json.load(open(path))
    index["components"]["scheduler"] = ["os", "system"]
    path.write_text(json.dumps(index))
    with pytest.raises(ValueError, match="can only come from"):
        sc.Pipeline.from_pretrained(str(tmp_path / "repo"))


# -- serve ------------------------------------------------------------------------
@pytest.fixture
def server(tiny_pipe):
    srv = make_server(tiny_pipe, port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_serve_generate(server, image, tmp_path):
    assert json.loads(urllib.request.urlopen(server + "/health").read()) == {"status": "ok"}
    info = json.loads(urllib.request.urlopen(server + "/v1/pipeline").read())
    assert info["pipeline"] == "SparseFlowPipeline" and info["inputs"] == ["image"] and "guidance_scale" in info["parameters"]
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    body = {"inputs": {"image": base64.b64encode(buf.getvalue()).decode()}, "seed": 0,
            "parameters": {"num_inference_steps": 3, "texture_size": 32, "resolution": 16}}
    status, a = post(server + "/v1/generate", body)
    assert status == 200 and a["outputs"][0]["format"] == "glb"
    (tmp_path / "a.glb").write_bytes(base64.b64decode(a["outputs"][0]["data"]))
    assert sc.load_mesh(str(tmp_path / "a.glb")).num_faces == a["outputs"][0]["num_faces"]
    _, b = post(server + "/v1/generate", body)
    assert a["outputs"][0]["data"] == b["outputs"][0]["data"]  # same seed, same bytes


def test_serve_returns_the_meshes(image, sphere):
    """The server needs no per-model code: it passes the parameters by name and encodes ``.meshes``."""
    from sculptors.pipelines.pipeline_utils import Pipeline
    from sculptors.serve.server import describe, run_request

    class Raw(Pipeline):
        def __call__(self, image, *, face_count: int = 100, output_type: str = "mesh", return_dict: bool = True):
            assert output_type == "mesh" and face_count == 7
            return sc.ImageTo3DOutput(meshes=[sphere])

    buf = io.BytesIO()
    image.save(buf, "PNG")
    body = {"inputs": {"image": base64.b64encode(buf.getvalue()).decode()}, "parameters": {"face_count": 7}}
    assert "output_type" not in describe(Raw())["parameters"]
    out = run_request(Raw(), body)["outputs"]
    assert len(out) == 1 and out[0]["num_faces"] == sphere.num_faces


def test_serve_rejects_bad_requests(server):
    assert post(server + "/v1/generate", {"inputs": {}})[0] == 400
    assert post(server + "/v1/generate", {"inputs": {"image": "/etc/passwd"}})[0] == 400
    ok_image = base64.b64encode(b"not an image").decode()
    assert post(server + "/v1/generate", {"inputs": {"image": ok_image}})[0] == 400
    buf = io.BytesIO()
    PIL.Image.new("RGB", (8, 8)).save(buf, format="PNG")
    img = base64.b64encode(buf.getvalue()).decode()
    status, err = post(server + "/v1/generate", {"inputs": {"image": img}, "parameters": {"return_dict": False}})
    assert status == 400 and "unknown parameters" in err["error"]
    assert post(server + "/v1/generate", {"inputs": {"image": img}, "output_format": "exe"})[0] == 400
    assert post(server + "/nope", {})[0] == 404


def test_serve_mesh_pipeline(sphere):
    retopo = st.RemeshPipeline()
    body = {"inputs": {"mesh": base64.b64encode(sc.export_to_glb(sphere)).decode(), "mesh_format": "glb"},
            "parameters": {"face_count": 500}, "output_format": "ply"}
    out = sc.serve.run_request(retopo, body)
    assert out["outputs"][0]["num_faces"] <= 510 and out["outputs"][0]["format"] == "ply"


def test_every_mesh_processor_takes_one_shape_or_a_list(sphere):
    """One input gives one result, a list gives a list, and output_type is a keyword everywhere."""
    import inspect

    from sculptors.testing import sphere_mesh

    small = sphere_mesh(8, radius=0.4)
    for proc in (sc.SDFMeshProcessor(), sc.Hunyuan3DMeshProcessor(), sc.Trellis2MeshProcessor(remesh_resolution=32),
                 sc.TrellisMeshProcessor()):
        one = proc.postprocess(small, output_type="raw" if "raw" in proc.output_types else "mesh")
        two = proc.postprocess([small, small], output_type="raw" if "raw" in proc.output_types else "mesh")
        assert isinstance(one, sc.Mesh) and isinstance(two, list) and len(two) == 2, type(proc).__name__
    for cls in (sc.SDFMeshProcessor, sc.DualGridMeshProcessor, sc.FlexiCubesMeshProcessor, sc.TriFlowMeshProcessor):
        assert "output_type" in inspect.signature(cls.postprocess).parameters, cls.__name__
