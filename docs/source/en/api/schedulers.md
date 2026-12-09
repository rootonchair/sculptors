# Schedulers

A scheduler drives the denoising loop of a flow-matching model: it sets the timesteps of a run and turns the model's prediction into the next latents. It is the `scheduler` component of a pipeline.

All schedulers inherit from [`SchedulerMixin`], which defines the interface the pipelines rely on, the same as in 🤗 Diffusers: `set_timesteps` once per run, then one `step` per entry of `timesteps`. A scheduler is also a [`ConfigMixin`], saved as `scheduler_config.json`.

| Scheduler | Order | Model calls per step |
|---|---|---|
| [`FlowMatchEulerScheduler`] | first | one |
| [`FlowMatchHeunScheduler`] | second | two |

A scheduler holds a config and no weights. Three settings cover the conventions of the supported models:

| Setting | Meaning | TripoSG | TRELLIS.2, Pixal3D |
|---|---|---|---|
| `shift` | The timestep shift of the schedule | set by the checkpoint | set per stage by the pipeline: 5.0 for the structure, 3.0 for shape and texture |
| `timestep_scale` | The scale of the timestep the model is called with | 1000 | 1000 |
| `prediction` | What the model predicts | `"data_minus_noise"` | `"velocity"` |

## Write a denoising loop

```py
import sculptors as sc

scheduler = sc.FlowMatchEulerScheduler(shift=3.0, timestep_scale=1000.0)
scheduler.set_timesteps(12, device="cuda")

for t in scheduler.timesteps:
    prediction = model(latents, t, cond, return_dict=False)[0]
    latents = scheduler.step(prediction, t, latents).prev_sample
```

## Swap the scheduler of a pipeline

Schedulers of the same family are built from each other's config:

```py
pipe.scheduler = sc.FlowMatchHeunScheduler.from_config(pipe.scheduler.config)
```

> [!WARNING]
> The pipelines are compared with their originals using the Euler scheduler they were released with. TRELLIS.2 and Pixal3D take their step sizes from a schedule computed in float64, as the original does, only with [`FlowMatchEulerScheduler`]; with another scheduler they still run, on its own float32 schedule.

## SchedulerMixin

[[autodoc]] SchedulerMixin
    - set_timesteps
    - step
    - scale_noise

## FlowMatchEulerScheduler

[[autodoc]] FlowMatchEulerScheduler
    - set_timesteps
    - step
    - scale_noise

## FlowMatchConsistencyScheduler

[[autodoc]] FlowMatchConsistencyScheduler
    - data_levels
    - set_timesteps
    - step

## FlowMatchHeunScheduler

[[autodoc]] FlowMatchHeunScheduler
    - set_timesteps
    - step

## SchedulerOutput

[[autodoc]] SchedulerOutput

## classifier_free_guidance

[[autodoc]] classifier_free_guidance
