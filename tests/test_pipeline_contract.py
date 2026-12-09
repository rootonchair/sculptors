"""The call contract of each task, checked on every pipeline class the library exports.

As in diffusers, pipelines share no call logic: each writes its own ``__call__``. This file is what keeps them
alike. The signature checks run on every class; the behaviour checks run on the dummy pipelines of
``sculptors.testing``, which are the reference implementation of each task; every model pipeline runs the same
behaviour checks in ``test_pipeline_common.py``.
"""

import inspect

import pytest
import torch

import sculptors as sc
import sculptors.testing as st
from sculptors.pipelines.pipeline_utils import DENOISING_ARGUMENTS, TEXTURE_ARGUMENTS, Pipeline
from sculptors.pipelines.task import TASKS

STEPS = dict(num_inference_steps=2)
# The class of each task defines its call; every pipeline of the task is checked against it.
TASK_CLASSES = {cls.task: cls for cls in (sc.ImageTo3DPipeline, sc.ImageTo3DGSPipeline, sc.TextTo3DPipeline, sc.MeshToMeshPipeline,
                                           sc.MeshTexturingPipeline)}
PIPELINES = sorted({cls for module in (sc, st) for cls in vars(module).values()
                    if isinstance(cls, type) and issubclass(cls, Pipeline) and cls.task is not None
                    and "__call__" in vars(cls) and cls not in TASK_CLASSES.values()},
                   key=lambda cls: cls.__name__)


def task_signature(task):
    """(inputs, {shared argument: default}) of a task, read from the ``__call__`` of its class."""
    params = list(inspect.signature(TASK_CLASSES[task].__call__).parameters.values())[1:]
    inputs = tuple(p.name for p in params if p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD)
    shared = {p.name: p.default for p in params if p.kind is inspect.Parameter.KEYWORD_ONLY}
    return inputs, shared


def test_every_task_has_a_class_that_defines_its_call():
    assert set(TASK_CLASSES) == set(TASKS)
    for task, cls in TASK_CLASSES.items():
        assert "__call__" in vars(cls) and cls.__call__.__doc__, task
        inputs, shared = task_signature(task)
        assert inputs and shared["return_dict"] is True
        for name in (*inputs, *shared):  # every argument is documented
            assert f"{name} (" in cls.__call__.__doc__, (task, name)
        with pytest.raises(NotImplementedError):
            cls()(*[None] * len(inputs))


def test_every_model_pipeline_is_covered():
    names = {cls.__name__ for cls in PIPELINES}
    assert {"TripoSGPipeline", "Trellis2Pipeline", "Pixal3DPipeline", "RemeshPipeline", "IdolPipeline",
            "SparseFlowPipeline", "SparseFlowShapePipeline", "SparseFlowTexturePipeline"} <= names
    for cls in vars(sc).values():  # every exported pipeline belongs to a task
        if isinstance(cls, type) and issubclass(cls, Pipeline) and "__call__" in vars(cls):
            assert cls.task in TASK_CLASSES and issubclass(cls, TASK_CLASSES[cls.task]), cls.__name__


@pytest.mark.parametrize("cls", PIPELINES, ids=lambda cls: cls.__name__)
def test_signature_follows_the_task(cls):
    params = inspect.signature(cls.__call__).parameters
    names = list(params)[1:]
    inputs, shared = task_signature(cls.task)
    assert tuple(names[: len(inputs)]) == inputs, "the task's inputs come first, in order"
    for name in names[len(inputs):]:  # everything else by keyword, so an argument can be added without breaking callers
        assert params[name].kind is inspect.Parameter.KEYWORD_ONLY, name
    for name, default in shared.items():  # the task's shared arguments, with the task's defaults
        assert name in params, f"{name} is part of the {cls.task} call"
        if name != "texture_size":  # the default size is the model's own
            assert params[name].default == default, name
    assert params["return_dict"].default is True
    assert "seed" not in params, "randomness comes from generator only"
    primary = TASK_CLASSES[cls.task].output_types[0]  # what the task returns: "mesh", or "gaussians" for image-to-3dgs
    assert primary in cls.output_types
    if "output_type" in params:
        assert params["output_type"].default == primary
    if cls.task in ("image-to-3d", "mesh-to-mesh"):
        assert params["face_count"].default is None, "None means the model's own default"
    if cls.task in ("image-to-3d", "image-to-3dgs"):
        assert "output_type" in params
    if cls.task == "image-to-3dgs":
        assert params["num_gaussians"].default is None, "None means the model's own default"

    # A group of arguments is present whole or not at all, under the same names everywhere.
    denoising = [name in params for name in DENOISING_ARGUMENTS]
    assert all(denoising) or not any(denoising), dict(zip(DENOISING_ARGUMENTS, denoising))
    if any(denoising):
        assert "latent" in cls.output_types and cls.stages, "a denoising pipeline names its samplings and can return latents"
        assert params["generator"].default is None and params["latents"].default is None
        assert params["callback_on_step_end"].default is None
    else:
        assert "guidance_scale" not in params and "latent" not in cls.output_types
    texture = [name in params for name in TEXTURE_ARGUMENTS]
    if cls.task == "image-to-3d":
        assert all(texture) or not any(texture)
        if all(texture):
            assert params["texture"].default is True
    elif cls.task == "mesh-texturing":
        assert "texture_size" in params


def test_image_to_3d_behaviour(tiny_pipe, image, tmp_path):
    for pipe in (tiny_pipe.shape_pipeline, tiny_pipe):
        extra = dict(texture_size=32, resolution=16) if pipe is tiny_pipe else {}
        run = lambda **kw: pipe(image=kw.pop("image", image), **{**STEPS, **extra, **kw})  # noqa: E731,B023
        out = run(generator=torch.Generator().manual_seed(0))
        assert isinstance(out, sc.ImageTo3DOutput) and out.latents is None and len(out.meshes) == 1
        mesh = out.meshes[0]
        assert isinstance(mesh, sc.Mesh) and mesh.device.type == "cpu" and float(mesh.vertices.abs().max()) <= 1.0
        assert mesh.metadata["pipeline"] and sc.export_to_glb(mesh, str(tmp_path / "m.glb"))  # export-ready as it is
        # the generator is the only randomness
        again = run(generator=torch.Generator().manual_seed(0)).meshes[0]
        assert torch.equal(mesh.vertices, again.vertices) and torch.equal(mesh.faces, again.faces)
        # the same starting noise gives the same shape, whatever the generator
        r, channels = tiny_pipe.structure_transformer.resolution, tiny_pipe.structure_transformer.in_channels
        noise = {"structure": torch.randn(1, channels, r, r, r, generator=torch.Generator().manual_seed(3))}
        a = run(latents=noise, generator=torch.Generator().manual_seed(1), output_type="latent").latents
        b = run(latents=noise, generator=torch.Generator().manual_seed(2), output_type="latent").latents
        assert torch.equal(a.coords, b.coords)
        # return_dict=False: the output's fields as a tuple, meshes first
        as_tuple = run(generator=torch.Generator().manual_seed(0), return_dict=False)
        assert isinstance(as_tuple, tuple) and torch.equal(as_tuple[0][0].vertices, mesh.vertices)
        # a list of images gives one mesh per image, and a generator per image is accepted
        two = run(image=[image, image.rotate(90)], generator=[torch.Generator().manual_seed(0), torch.Generator().manual_seed(1)])
        assert len(two.meshes) == 2
        # "latent" decodes nothing
        latent = run(output_type="latent", generator=torch.Generator().manual_seed(0))
        assert latent.meshes is None and latent.latents is not None
        with pytest.raises(ValueError, match="output_type"):
            run(output_type="nope")
        # face_count is a budget for the finished mesh
        assert run(generator=torch.Generator().manual_seed(0), face_count=60, texture=False).meshes[0].num_faces < mesh.num_faces \
            if pipe is tiny_pipe else True


def test_per_stage_settings(tiny_pipe, image, monkeypatch):
    """One number sets every sampling; a dict names stages and leaves the others at their defaults."""
    pipe, seen = tiny_pipe.shape_pipeline, []
    denoise = pipe.denoise
    monkeypatch.setattr(pipe, "denoise", lambda model, latents, cond, steps, guidance, callback, stage: (
        seen.append((stage, steps, guidance)) or denoise(model, latents, cond, steps, guidance, callback, stage)))
    pipe(image=image, num_inference_steps=2, guidance_scale=1.5, output_type="latent")
    pipe(image=image, num_inference_steps={"structure": 2, "shape": 3}, guidance_scale={"shape": 1.0}, output_type="latent")
    assert seen == [("structure", 2, 1.5), ("shape", 2, 1.5), ("structure", 2, 3.0), ("shape", 3, 1.0)]
    with pytest.raises(ValueError, match="unknown stage"):
        pipe(image=image, num_inference_steps={"texture": 2})
    stages = []
    pipe(image=image, output_type="latent", callback_on_step_end=lambda p, stage, step, t, data: stages.append((stage, step)), **STEPS)
    assert stages == [("structure", 0), ("structure", 1), ("shape", 0), ("shape", 1)]


def test_mesh_tasks_behaviour(tiny_pipe, image, sphere):
    moved = sphere.transformed(3.0, [1.0, -2.0, 0.5])
    out = st.RemeshPipeline()(mesh=[moved, sphere], face_count=500)
    assert isinstance(out, sc.MeshOutput) and len(out.meshes) == len(out.reports) == 2
    assert torch.allclose(out.meshes[0].bounds, moved.bounds, atol=0.1)  # scale and position are kept
    low = out.meshes[1]
    tex = tiny_pipe.texture_pipeline(mesh=low, image=image, texture_size=32, resolution=16, **STEPS)
    assert isinstance(tex, sc.MeshOutput) and tex.meshes[0].material is not None
    done = tex.meshes[0]  # the geometry is returned unchanged: the same triangles (vertices are split at UV seams)
    assert torch.equal(done.vertices[done.faces], low.vertices[low.faces])
    assert low.material is None  # and the input is not modified
