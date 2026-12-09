# Pipeline callbacks

A callback is a function the pipeline calls at the end of every denoising step. Use it to report progress, to look at intermediate latents, or to change them before the next step.

Pass it as `callback_on_step_end`. It has this signature on every pipeline:

```py
def callback(pipe, stage, step, timestep, callback_kwargs):
    ...
    return callback_kwargs
```

| Argument | Meaning |
|---|---|
| `pipe` | The pipeline |
| `stage` | The name of the sampling the step belongs to, one of `pipe.stages` |
| `step` | The index of the step within that sampling, starting at 0 for each stage |
| `timestep` | The noise level of the step just taken, as the scheduler counts it: σ times 1000, from 1000 (noise) towards 0 (data), as a 0-dim tensor on the pipeline's device. It is the same on every pipeline, whatever the model's own convention |
| `callback_kwargs` | A dict with the current `latents` |

The function may return a dict with `latents` to replace them. Returning `None`, or the dict unchanged, leaves the sampling as it is.

> [!TIP]
> This differs from 🤗 Diffusers in one place: the callback also receives `stage`, because one call of a 3D pipeline can run several samplings.

## Report progress

Every sampling already shows a progress bar labelled with its stage, so a callback is not needed for that; see [Logging](../api/logging). Use a callback to send progress somewhere else, such as a job queue or a web page.

```py
import PIL.Image
import torch
import sculptors as sc

pipe = sc.Pipeline.from_pretrained("sculptors-community/TRELLIS.2-4B")
pipe.enable_model_cpu_offload("cuda")

def progress(pipe, stage, step, timestep, callback_kwargs):
    print(f"{stage}: step {step + 1}")

mesh = pipe(image=PIL.Image.open("object.png"), callback_on_step_end=progress).meshes[0]
# structure: step 1
# ...
# shape: step 1
# ...
```

The number of steps of a stage is what you passed as `num_inference_steps`, or the model's default: 50 for TripoSG and 12 per stage for TRELLIS.2 and Pixal3D.

## Record intermediate latents

The latents are tensors of the stage's own form. Clone them if you keep them, because the pipeline goes on to modify its own.

```py
history = []

def record(pipe, stage, step, timestep, callback_kwargs):
    if stage == "shape":
        history.append(callback_kwargs["latents"].detach().float().cpu().clone())

out = pipe(image=image, callback_on_step_end=record)
```

| Pipeline | Stage | Latents |
|---|---|---|
| TripoSG | `shape` | `(batch_size, num_tokens, 64)` |
| TRELLIS.2, Pixal3D | `structure` | `(1, 4096, 8)`: one token per voxel of the 16^3 grid |
| TRELLIS.2, Pixal3D | `shape`, `shape_hr`, `texture` | `(1, num_voxels, 32)`: one token per occupied voxel |

## Change the latents

Return a dict with new `latents` to steer the sampling. This example adds a little noise back during the first steps of TripoSG's sampling.

```py
def perturb(pipe, stage, step, timestep, callback_kwargs):
    latents = callback_kwargs["latents"]
    if step < 5:
        latents = latents + 0.01 * torch.randn_like(latents)
    return {"latents": latents}

mesh = pipe(image=image, callback_on_step_end=perturb).meshes[0]
```

The returned tensor must keep the shape, the device and the dtype of the one received.

## Callbacks on the stage methods

The stage methods of [`Trellis2Pipeline`] take the same argument, and call it with the name of their stage. See [Running a pipeline stage by stage](stage_by_stage).

## Stop a run early

A callback can stop the call, as in 🤗 Diffusers: set `pipe._interrupt = True`. The sampling stops after the current step, the samplings of later stages are skipped, and the call finishes with the latents it has. Every call starts with the flag cleared; `pipe.interrupt` reads it.

```py
def stop_after(step_limit):
    def callback(pipe, stage, step, timestep, callback_kwargs):
        if step + 1 >= step_limit:
            pipe._interrupt = True
        return callback_kwargs
    return callback

latents = pipe(image=image, output_type="latent", callback_on_step_end=stop_after(10)).latents
```
