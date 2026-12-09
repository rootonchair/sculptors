"""The base classes every component is built on, as in diffusers and transformers: one for models, one for
schedulers, one for processors, one for outputs, and one config mechanism under all of them."""

import copy
import importlib.util
import inspect
import json
import os

import pytest
import torch

import sculptors as sc
import sculptors.testing as st
from conversion_utils import LAYOUT_VERSION, start_conversion, write_index
from sculptors.testing.transformer_sparseflow import StructureFlowTransformer


def exported(base):
    return sorted({cls for module in (sc, st) for cls in vars(module).values()
                   if isinstance(cls, type) and issubclass(cls, base) and cls is not base}, key=lambda cls: cls.__name__)


def test_config_is_frozen_and_read_by_attribute():
    scheduler = sc.FlowMatchEulerScheduler(shift=3.0)
    assert isinstance(scheduler.config, sc.FrozenDict)
    assert scheduler.config.shift == scheduler.config["shift"] == 3.0 and scheduler.config.timestep_scale == 1.0  # defaults too
    with pytest.raises(TypeError):
        scheduler.config["shift"] = 1.0
    with pytest.raises(TypeError):
        scheduler.config.shift = 1.0
    assert copy.deepcopy(scheduler).config == scheduler.config


@pytest.mark.parametrize("cls", exported(sc.ModelMixin), ids=lambda cls: cls.__name__)
def test_every_model_is_a_config_object(cls):
    assert issubclass(cls, sc.ConfigMixin) and cls.config_name == "config.json"
    assert getattr(cls.__init__, "_registers_config", False)
    for name in ("forward", "encode", "decode"):  # a call that returns an output can return a tuple instead
        if name in vars(cls):
            assert "return_dict" in inspect.signature(getattr(cls, name)).parameters or cls.__name__ in ("PatchImageEncoder", "SparseSDFVAE"), name


def test_model_config_round_trip(tmp_path):
    model = StructureFlowTransformer(resolution=4, dim=32, context_dim=32, depth=1, num_heads=2)
    assert model.config.dim == 32 and model.config.in_channels == 1  # arguments and defaults
    model.save_pretrained(tmp_path)
    with open(tmp_path / "config.json") as f:
        saved = json.load(f)
    assert saved["_class_name"] == "StructureFlowTransformer" and saved["dim"] == 32 and "_sculptors_version" in saved
    loaded = StructureFlowTransformer.from_pretrained(tmp_path)
    assert loaded.config == model.config
    x, t, cond = torch.randn(1, 1, 4, 4, 4), torch.tensor([0.5]), torch.randn(1, 3, 32)
    with torch.no_grad():
        out = loaded(x, t, cond)
        assert isinstance(out, sc.TransformerOutput) and isinstance(out, sc.BaseOutput)
        as_tuple = loaded(x, t, cond, return_dict=False)
    assert isinstance(as_tuple, tuple) and torch.equal(as_tuple[0], out.sample)
    assert torch.equal(out[0], out.sample) and torch.equal(out["sample"], out.sample)  # by position and by name
    with torch.no_grad():
        assert torch.allclose(out.sample, model.eval()(x, t, cond).sample, atol=1e-6)  # the weights came back

    model.save_pretrained(tmp_path, variant="fp16")
    assert os.path.isfile(tmp_path / "model.fp16.safetensors")


def test_a_model_must_register_its_config():
    with pytest.raises(TypeError, match="register_to_config"):
        class Undecorated(sc.ModelMixin):
            def __init__(self, dim: int = 4):
                super().__init__()


def test_schedulers_share_a_base_class(tmp_path):
    schedulers = exported(sc.SchedulerMixin)
    assert {sc.FlowMatchEulerScheduler, sc.FlowMatchHeunScheduler} <= set(schedulers)
    for cls in schedulers:
        assert issubclass(cls, sc.ConfigMixin) and cls.config_name == "scheduler_config.json"
    base = sc.SchedulerMixin()
    for call in (lambda: base.set_timesteps(2), lambda: base.step(None, 0, None), lambda: base.scale_noise(None, 0, None)):
        with pytest.raises(NotImplementedError):
            call()

    euler = sc.FlowMatchEulerScheduler(shift=3.0, timestep_scale=1000.0)
    euler.save_pretrained(tmp_path)
    assert os.path.isfile(tmp_path / "scheduler_config.json")
    heun = sc.FlowMatchHeunScheduler.from_config(sc.FlowMatchEulerScheduler.from_pretrained(tmp_path).config)
    assert heun.config == euler.config and heun.order == 2
    euler.set_timesteps(2)
    sample = torch.randn(1, 4)
    out = euler.step(torch.ones(1, 4), euler.timesteps[0], sample)
    assert isinstance(out, sc.SchedulerOutput) and isinstance(out, sc.BaseOutput)
    euler.set_timesteps(2)
    assert torch.equal(euler.step(torch.ones(1, 4), euler.timesteps[0], sample, return_dict=False)[0], out.prev_sample)


def test_processors_share_a_base_class(sphere):
    processors = exported(sc.BaseProcessor)
    assert {sc.ImageProcessor, sc.TripoSGImageProcessor, sc.Trellis2ImageProcessor, sc.MeshProcessor, sc.Trellis2MeshProcessor,
            sc.Pixal3DImageProcessor, sc.Pixal3DMeshProcessor, sc.TripoSGMeshProcessor} <= set(processors)
    for cls in processors:
        assert cls.config_name == "preprocessor_config.json"
        assert cls.__call__ is sc.BaseProcessor.__call__, "a processor implements preprocess; the call is the base's"
        own = {name for klass in cls.__mro__[:-3] for name in vars(klass)}
        assert own & {"preprocess", "postprocess"}, "a processor prepares inputs, finishes outputs, or both"
    with pytest.raises(NotImplementedError):
        sc.BaseProcessor()()
    proc = sc.SDFMeshProcessor(resolution=16)
    called, direct = proc(meshes=sphere), proc.preprocess(meshes=sphere)
    assert isinstance(called, sc.BatchFeature) and torch.equal(called.sdf.feats, direct.sdf.feats)


def test_from_pretrained_takes_the_same_first_argument_everywhere():
    for fn in (sc.Pipeline.from_pretrained, sc.ModelMixin.from_pretrained, sc.ConfigMixin.from_pretrained, sc.ConfigMixin.load_config,
               sc.AutoMeshImageProcessor.from_pretrained):
        assert list(inspect.signature(fn).parameters)[0] == "pretrained_model_name_or_path", fn.__qualname__


def test_conversion_writes_its_index_last_and_nothing_is_converted_at_load_time(tmp_path):
    with open(tmp_path / "sculptors_index.json", "w") as f:
        json.dump({"_class_name": "TripoSGPipeline", "components": {}}, f)
    start_conversion(str(tmp_path))  # a folder without an index is an unfinished conversion
    assert not (tmp_path / "sculptors_index.json").exists()
    write_index(str(tmp_path), "TripoSGPipeline", "VAST-AI/TripoSG", {}, dtype="float16")
    with open(tmp_path / "sculptors_index.json") as f:
        index = json.load(f)
    assert index["_layout_version"] == LAYOUT_VERSION == 5 and index["_converted_from"] == "VAST-AI/TripoSG" and index["_dtype"] == "float16"
    # the package holds no converter: the scripts are outside it, as in diffusers
    assert not hasattr(sc, "convert") and importlib.util.find_spec("sculptors.convert") is None
    # loading a model's original repository says where the converted one and the script are
    original = tmp_path / "original"
    original.mkdir()
    from sculptors.pipelines.pipeline_utils import _read_index

    with pytest.raises(FileNotFoundError, match="sculptors-community/TripoSG.*convert_triposg_to_sculptors.py"):
        _read_index(str(original), "VAST-AI/TripoSG")
    with pytest.raises(FileNotFoundError, match="not a sculptors pipeline repo"):
        sc.Pipeline.from_pretrained(str(original))


@pytest.mark.parametrize("model", ["TripoSG", "Trellis2", "Pixal3D"])
def test_every_model_has_its_own_processors(model):
    image, mesh, pipeline = (getattr(sc, f"{model}{kind}") for kind in ("ImageProcessor", "MeshProcessor", "Pipeline"))
    assert issubclass(image, sc.ImageProcessor) and issubclass(mesh, sc.BaseProcessor)
    assert "postprocess" in {name for klass in mesh.__mro__ for name in vars(klass)}
    assert f"self.mesh_processor = {mesh.__name__}(" in inspect.getsource(pipeline.__init__)  # built in __init__


def test_mesh_processors_follow_the_output_type_of_the_model(sphere):
    assert issubclass(sc.TripoSGMeshProcessor, sc.SDFMeshProcessor) and issubclass(sc.SDFMeshProcessor, sc.MeshProcessor)
    assert issubclass(sc.Trellis2MeshProcessor, sc.DualGridMeshProcessor) and issubclass(sc.Pixal3DMeshProcessor, sc.DualGridMeshProcessor)
    assert sc.SDFMeshProcessor.output_types == ("mesh", "sdf") and sc.DualGridMeshProcessor.output_types == ("mesh", "raw")

    # a signed distance field in, a mesh out
    proc, grid = sc.TripoSGMeshProcessor(), st.sphere_sdf(32)
    mesh = proc.postprocess(grid)
    assert isinstance(mesh, sc.Mesh) and sc.geom.is_watertight(mesh) and mesh.device.type == "cpu"
    assert proc.postprocess(grid, output_type="sdf") is not None and len(proc.postprocess([grid, grid])) == 2
    low, reports = proc.postprocess(grid, face_count=300, return_reports=True)
    assert low.num_faces < mesh.num_faces and reports[0]["remeshed"] is False  # the surface of a field is closed
    assert proc.postprocess(mesh, face_count=300).num_faces == low.num_faces  # a mesh skips the extraction
    with pytest.raises(ValueError, match="output_type"):
        proc.postprocess(grid, output_type="raw")
    with pytest.raises(ValueError, match="fields"):
        proc.postprocess(mesh, output_type="sdf")
    # only the processor of a field prepares meshes: the others' models take none
    assert proc.preprocess(meshes=sphere, resolution=16).sdf.feats.shape[1] == 1
    for cls in (sc.Trellis2MeshProcessor, sc.Pixal3DMeshProcessor, sc.TrellisMeshProcessor):
        with pytest.raises(NotImplementedError, match="does not take a mesh"):
            cls().preprocess(meshes=sphere)
        assert "resolution" not in cls().config and "band_voxels" not in cls().config


def test_the_base_mesh_processor_is_an_interface(sphere):
    """It does no work: extraction, repair and face reduction belong to the class of each kind of output."""
    base = sc.MeshProcessor()
    assert dict(base.config) == {} and base.output_types == ("mesh",)
    with pytest.raises(NotImplementedError):
        base.postprocess(sphere)
    with pytest.raises(NotImplementedError):
        base.preprocess(meshes=sphere)
    assert set(inspect.signature(sc.MeshProcessor.postprocess).parameters) == {"self", "args", "kwargs"}  # no shared arguments
    for cls in (sc.SDFMeshProcessor, sc.DualGridMeshProcessor, sc.FlexiCubesMeshProcessor):  # each declares face_count itself
        assert "postprocess" in vars(cls) and inspect.signature(cls.postprocess).parameters["face_count"].default is None
    # nothing is closed or simplified unless asked
    half = sc.Mesh(sphere.vertices, sphere.faces[sphere.vertices[sphere.faces][:, :, 0].mean(1) > 0]).compact()
    assert sc.SDFMeshProcessor().postprocess(half) is half


def test_a_pipeline_reads_its_components_from_init(tiny_pipe):
    expected, optional = sc.TripoSGPipeline._get_signature_keys()
    assert expected == ["image_processor", "image_encoder", "transformer", "vae", "scheduler", "background_remover"]
    assert optional == ["background_remover"]
    expected, optional = sc.Pixal3DPipeline._get_signature_keys()
    assert "feature_upsampler" in expected and "feature_upsampler" not in optional and "texture_decoder" in optional
    assert not hasattr(sc.Pipeline, "component_names") and not hasattr(sc.Pipeline, "register_components")
    assert list(tiny_pipe.components) == type(tiny_pipe)._get_signature_keys()[0]

    class Forgetful(sc.ImageTo3DPipeline):
        def __init__(self, image_processor):
            self.register_modules(image_processor=image_processor)

    with pytest.raises(RuntimeError, match="super"):
        Forgetful(sc.ImageProcessor())

    class Small(sc.ImageTo3DPipeline):
        _optional_components = ("background_remover",)

        def __init__(self, image_processor, background_remover=None, strength: float = 1.0):  # strength is a setting, not a component
            super().__init__()
            self.register_modules(image_processor=image_processor, background_remover=background_remover)

    assert Small._get_signature_keys() == (["image_processor", "background_remover"], ["background_remover"])
    assert list(Small(sc.ImageProcessor()).components) == ["image_processor", "background_remover"]
    with pytest.raises(ValueError, match="needs the component"):
        Small(None)


def test_a_pipeline_is_a_config_mixin_whose_config_names_its_components(tiny_pipe, tmp_path):
    assert isinstance(tiny_pipe, sc.ConfigMixin) and sc.Pipeline.config_name == "sculptors_index.json"
    assert list(tiny_pipe.config) == list(tiny_pipe.components)
    assert tiny_pipe.config.scheduler == ["sculptors", type(tiny_pipe.scheduler).__name__]
    assert tiny_pipe.config.background_remover == [None, None]
    tiny_pipe.save_pretrained(tmp_path)
    with open(tmp_path / "sculptors_index.json") as f:
        stored = json.load(f)["components"]
    assert all(stored[name] == entry for name, entry in tiny_pipe.config.items() if entry[0])
    before = tiny_pipe.scheduler
    try:  # replacing a component keeps the config in step
        tiny_pipe.scheduler = sc.FlowMatchHeunScheduler.from_config(before.config)
        assert tiny_pipe.config.scheduler == ["sculptors", "FlowMatchHeunScheduler"]
    finally:
        tiny_pipe.scheduler = before
    with pytest.raises(TypeError, match="from_pretrained"):
        type(tiny_pipe).from_config(tiny_pipe.config)


def test_no_pipeline_inherits_from_another_pipeline():
    """As in diffusers: a pipeline derives from its task class and mixins, and copies what it shares with another."""
    pipelines = [cls for cls in exported(sc.Pipeline) if cls.__module__ != "sculptors.pipelines.pipeline_utils" and "__call__" in vars(cls)]  # not the task classes
    assert sc.Pixal3DPipeline in pipelines and sc.Trellis2Pipeline in pipelines
    for cls in pipelines:
        parents = [base for base in cls.__mro__[1:] if base in pipelines]
        assert not parents, f"{cls.__name__} inherits from {[p.__name__ for p in parents]}"
    from sculptors.pipelines.pixal3d.pipeline_pixal3d import Pixal3DOutput
    from sculptors.pipelines.trellis2.pipeline_trellis2 import Trellis2Output

    assert not issubclass(Pixal3DOutput, Trellis2Output)


def test_processors_register_their_config_with_the_decorator(tmp_path):
    for cls in exported(sc.BaseProcessor):
        owner = next(klass for klass in cls.__mro__ if "__init__" in vars(klass))
        assert getattr(owner.__init__, "_registers_config", False), cls.__name__
    proc = sc.Pixal3DImageProcessor(size=64)
    assert proc.config.crop_scale == 1.1 and proc.config.size == 64 and proc.config.image_mean == [0.485, 0.456, 0.406]
    proc.save_pretrained(tmp_path)
    assert sc.AutoMeshImageProcessor.from_pretrained(tmp_path).config == proc.config and type(sc.AutoMeshImageProcessor.from_pretrained(tmp_path)) is type(proc)
    dual = sc.Trellis2MeshProcessor(face_count=1000)
    assert dual.config.face_count == 1000 and dual.config.remesh_resolution == 512  # its own settings only


def test_from_config_warns_about_entries_it_does_not_take():
    import sculptors.testing as st

    with st.CaptureLogger() as logs:
        proc = sc.TripoSGImageProcessor.from_config({"size": 32, "_class_name": "TripoSGImageProcessor", "colour": "red"})
    assert proc.config.size == 32 and "['colour']" in logs.out and "_class_name" not in logs.out


def test_auto_processor_refuses_a_class_that_is_not_a_processor(tmp_path):
    import json

    (tmp_path / "preprocessor_config.json").write_text(json.dumps({"_class_name": "TripoSGPipeline"}))
    with pytest.raises(ValueError, match="not a sculptors processor"):
        sc.AutoMeshImageProcessor.from_pretrained(str(tmp_path))
