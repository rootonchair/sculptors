# Samplers

A sampler drives the denoising loop of a flow-matching model: it sets the timesteps of a run and turns the model's prediction into the next latents. It is the `sampler` component of a pipeline, and it has the interface of a scheduler in 🤗 Diffusers: `set_timesteps`, then one `step` per timestep.

| Sampler | Order | Model calls per step |
|---|---|---|
| [`FlowMatchEulerSampler`] | first | one |
| [`FlowMatchHeunSampler`] | second | two |

A sampler holds a config and no weights. Three settings cover the conventions of the supported models:

| Setting | Meaning | TripoSG | TRELLIS.2, Pixal3D |
|---|---|---|---|
| `shift` | The timestep shift of the schedule | set by the checkpoint | set per stage by the pipeline: 5.0 for the structure, 3.0 for shape and texture |
| `timestep_scale` | The scale of the timestep the model is called with | 1000 | 1000 |
| `prediction` | What the model predicts | `"data_minus_noise"` | `"velocity"` |

## Write a denoising loop

```py
import sculptors as sc

sampler = sc.FlowMatchEulerSampler(shift=3.0, timestep_scale=1000.0)
sampler.set_timesteps(12, device="cuda")

for t in sampler.timesteps:
    prediction = model(latents, t, cond)
    latents = sampler.step(prediction, t, latents).prev_sample
```

## Swap the sampler of a pipeline

Samplers of the same family are built from each other's config:

```py
pipe.sampler = sc.FlowMatchHeunSampler.from_config(pipe.sampler.config)
```

> [!WARNING]
> The pipelines are compared with their originals using the Euler sampler they were released with. TRELLIS.2 and Pixal3D take their step sizes from a schedule computed in float64, as the original does, only with [`FlowMatchEulerSampler`]; with another sampler they still run, on its own float32 schedule.

## FlowMatchEulerSampler

[[autodoc]] FlowMatchEulerSampler
    - set_timesteps
    - step
    - scale_noise

## FlowMatchHeunSampler

[[autodoc]] FlowMatchHeunSampler
    - set_timesteps
    - step

## SamplerOutput

[[autodoc]] samplers.flow_match.SamplerOutput

## classifier_free_guidance

[[autodoc]] classifier_free_guidance
