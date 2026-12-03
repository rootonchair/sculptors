# Samplers

A sampler drives the denoising loop of a flow-matching model: it sets the timesteps and turns the model's prediction into the next latents. It is the `sampler` component of a pipeline and plays the role a scheduler plays in 🤗 Diffusers.

| Sampler | Order | Model calls per step |
|---|---|---|
| [`FlowMatchEulerSampler`] | first | one |
| [`FlowMatchHeunSampler`] | second | two |

- **`shift`** above 1 spends more of the steps at high noise. A pipeline whose stages use different shifts passes it per run to `set_timesteps`.
- **`timestep_scale`** is the scale the model expects its timestep on: 1000 for the supported models.
- **`prediction`** says what the model predicts: `"velocity"`, or `"data_minus_noise"` for TripoSG.

The supported pipelines are checked against their originals with the Euler sampler they were released with.

```python
sampler = sc.FlowMatchEulerSampler(shift=3.0, timestep_scale=1000.0)
sampler.set_timesteps(12, device="cuda")
for t in sampler.timesteps:
    latents = sampler.step(model(latents, t, cond), t, latents).prev_sample
```

## FlowMatchEulerSampler

[[autodoc]] FlowMatchEulerSampler
    - set_timesteps
    - step

## FlowMatchHeunSampler

[[autodoc]] FlowMatchHeunSampler
    - set_timesteps
    - step

## classifier_free_guidance

[[autodoc]] classifier_free_guidance
