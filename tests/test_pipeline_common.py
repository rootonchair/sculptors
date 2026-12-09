"""Checks every model pipeline must pass, run on the tiny pipelines of ``dummies.py`` (diffusers'
``PipelineTesterMixin``, for the call contract of each task): determinism, save/load, ``return_dict``, batches,
offload, half precision, the scheduler and the callback, and the round trip of every model and processor."""

import pytest
import torch

import sculptors as sc
from dummies import DUMMIES, flat
from sculptors.testing import torch_device

NAMES = sorted(DUMMIES)


@pytest.fixture(scope="module", params=NAMES)
def case(request):
    dummy = DUMMIES[request.param]
    pipe = dummy.build().to(torch_device)
    for module in pipe._modules():  # as from_pretrained loads them
        module.eval()
    return request.param, dummy, pipe


def run(pipe, inputs, seed=0, **kw):
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    return pipe(**{**inputs, "output_type": "latent", "generator": generator, **kw})


def test_same_generator_same_result(case):
    _, dummy, pipe = case
    a, b = run(pipe, dummy.inputs()), run(pipe, dummy.inputs())
    assert torch.equal(flat(a.latents), flat(b.latents)) and flat(a.latents).numel() > 0
    assert not torch.equal(flat(a.latents), flat(run(pipe, dummy.inputs(), seed=1).latents))


def test_save_load_gives_the_same_result(case, tmp_path):
    name, dummy, pipe = case
    pipe.save_pretrained(str(tmp_path / "pipe"))
    loaded = sc.Pipeline.from_pretrained(str(tmp_path / "pipe")).to(torch_device)
    assert type(loaded) is type(pipe), name
    assert torch.equal(flat(run(pipe, dummy.inputs()).latents), flat(run(loaded, dummy.inputs()).latents))


def test_return_dict_false_is_the_tuple_of_fields(case):
    _, dummy, pipe = case
    out = run(pipe, dummy.inputs())
    as_tuple = run(pipe, dummy.inputs(), return_dict=False)
    assert isinstance(as_tuple, tuple) and len(as_tuple) == len(out.to_tuple())
    for a, b in zip(out.to_tuple(), as_tuple):
        assert (a is None) == (b is None) and torch.equal(flat(a), flat(b))


def test_a_batch_matches_its_items_run_alone(case):
    """A list of inputs with a generator each gives what each input gives alone with its generator."""
    _, dummy, pipe = case
    first, second = dummy.inputs(), {**dummy.inputs(), **dummy.other_input()}
    key = next(k for k in ("image", "prompt", "mesh") if k in first)
    both = pipe(**{**first, key: [first[key], second[key]], "output_type": "latent",
                   "generator": [torch.Generator().manual_seed(0), torch.Generator().manual_seed(1)]})
    alone = [run(pipe, first, seed=0), run(pipe, second, seed=1)]
    for i in range(2):
        batched = both.latents[i] if isinstance(both.latents, (list, tuple)) else both.latents[i:i + 1]
        single = alone[i].latents[0] if isinstance(alone[i].latents, (list, tuple)) else alone[i].latents
        assert torch.allclose(flat(batched), flat(single), atol=1e-4), i


def test_offload_gives_the_same_result(case):
    _, dummy, pipe = case
    expected = flat(run(pipe, dummy.inputs()).latents)
    pipe.enable_model_cpu_offload(torch_device)
    try:
        assert torch.allclose(flat(run(pipe, dummy.inputs()).latents), expected, atol=1e-5)
    finally:
        pipe._set_offload(None)
        pipe.to(torch_device)


def test_bfloat16_runs(case, tmp_path):
    _, dummy, pipe = case
    pipe.save_pretrained(str(tmp_path / "pipe"))
    half = sc.Pipeline.from_pretrained(str(tmp_path / "pipe"), dtype=torch.bfloat16).to(torch_device)
    latents = flat(run(half, dummy.inputs()).latents)
    assert latents.numel() > 0 and torch.isfinite(latents).all()


def test_another_scheduler_is_used(case):
    """The pipeline steps through a swapped scheduler, rather than ignoring it."""
    _, dummy, pipe = case
    assert type(pipe.scheduler) is dummy.stock_scheduler
    expected = flat(run(pipe, dummy.inputs()).latents)
    stock = pipe.scheduler
    try:
        if isinstance(stock, sc.FlowMatchConsistencyScheduler):
            pipe.scheduler = sc.FlowMatchEulerScheduler(timestep_scale=1000.0)
        else:
            pipe.scheduler = sc.FlowMatchHeunScheduler.from_config(stock.config)
        swapped = flat(run(pipe, dummy.inputs()).latents)
    finally:
        pipe.scheduler = stock
    assert torch.isfinite(swapped).all() and not torch.equal(swapped, expected)


def test_callback_receives_the_noise_level_from_noise_to_data(case):
    _, dummy, pipe = case
    seen = {}

    def callback(p, stage, step, timestep, kwargs):
        assert p is pipe and "latents" in kwargs
        seen.setdefault(stage, []).append(timestep)

    run(pipe, dummy.inputs(), callback_on_step_end=callback)
    assert seen and set(seen) <= set(pipe.stages)
    for stage, times in seen.items():
        assert all(torch.is_tensor(t) and t.ndim == 0 and t.device.type == torch.device(torch_device).type for t in times), stage
        values = [float(t) for t in times]
        assert abs(values[0] - 1000) < 1e-3 and all(a >= b for a, b in zip(values, values[1:])), (stage, values)


def test_unknown_output_type_raises(case):
    _, dummy, pipe = case
    with pytest.raises(ValueError, match="output_type"):
        pipe(**{**dummy.inputs(), "output_type": "nope"})


def test_every_model_and_processor_round_trips(case, tmp_path):
    """Each model component saves and loads with the same config and weights, in eval mode; each scheduler with the
    same config and schedule; each processor (the loaded component and the mesh processor the pipeline builds) with
    the same config and class."""
    name, _, pipe = case
    for comp_name, comp in pipe.components.items():
        folder = tmp_path / comp_name
        if isinstance(comp, sc.ModelMixin):
            comp.save_pretrained(str(folder))
            loaded = type(comp).from_pretrained(str(folder))
            assert dict(loaded.config) == dict(comp.config) and not loaded.training, (name, comp_name)
            assert dict(type(comp).from_config(comp.config).config) == dict(comp.config)
            state, back = comp.state_dict(), loaded.state_dict()
            assert state.keys() == back.keys() and all(torch.equal(state[k].cpu(), back[k]) for k in state), (name, comp_name)
        elif isinstance(comp, sc.SchedulerMixin):
            comp.save_pretrained(str(folder))
            loaded = type(comp).from_pretrained(str(folder))
            assert dict(loaded.config) == dict(comp.config), (name, comp_name)
            comp.set_timesteps(4)
            loaded.set_timesteps(4)
            assert torch.equal(loaded.timesteps, comp.timesteps) and torch.equal(loaded.sigmas, comp.sigmas), (name, comp_name)
        elif isinstance(comp, sc.BaseProcessor):
            comp.save_pretrained(str(folder))
            loaded = sc.AutoMeshImageProcessor.from_pretrained(str(folder))
            assert type(loaded) is type(comp) and dict(loaded.config) == dict(comp.config), (name, comp_name)
    mesh_processor = getattr(pipe, "mesh_processor", None)
    if isinstance(mesh_processor, sc.BaseProcessor):
        mesh_processor.save_pretrained(str(tmp_path / "mesh_processor"))
        loaded = sc.AutoMeshImageProcessor.from_pretrained(str(tmp_path / "mesh_processor"))
        assert type(loaded) is type(mesh_processor) and dict(loaded.config) == dict(mesh_processor.config), name


def test_every_model_pipeline_is_in_the_registry():
    from test_pipeline_contract import PIPELINES

    model_pipelines = {cls for cls in PIPELINES if cls.__module__.startswith("sculptors.pipelines.")}
    covered = {type(DUMMIES[n].build()) for n in NAMES}
    assert model_pipelines <= covered, sorted(c.__name__ for c in model_pipelines - covered)


def test_torch_dtype_and_variant(tmp_path):
    """`torch_dtype` is another name for `dtype`, and a pipeline saved with a variant loads with it."""
    dummy = DUMMIES["Hunyuan3D-2"]
    pipe = dummy.build()
    pipe.save_pretrained(str(tmp_path / "pipe"), variant="fp16")
    assert (tmp_path / "pipe" / "transformer" / "model.fp16.safetensors").is_file()
    loaded = sc.Pipeline.from_pretrained(str(tmp_path / "pipe"), torch_dtype=torch.bfloat16, variant="fp16")
    assert loaded.transformer.dtype == torch.bfloat16
    with pytest.raises(TypeError, match="not both"):
        sc.Pipeline.from_pretrained(str(tmp_path / "pipe"), dtype=torch.float32, torch_dtype=torch.float16, variant="fp16")


def test_interrupt_stops_the_call_after_the_step(case):
    """A callback that sets `_interrupt` stops the sampling after that step and skips later samplings; the next call
    runs in full."""
    _, dummy, pipe = case
    steps = []

    def stop_after_first(p, stage, step, timestep, kwargs):
        steps.append((stage, step))
        p._interrupt = True

    run(pipe, dummy.inputs(), callback_on_step_end=stop_after_first)
    assert steps == [(pipe.stages[0], 0)] and pipe.interrupt
    steps.clear()
    run(pipe, dummy.inputs(), callback_on_step_end=lambda p, stage, step, t, kw: steps.append(stage))
    assert len(steps) > 1 and not pipe.interrupt
