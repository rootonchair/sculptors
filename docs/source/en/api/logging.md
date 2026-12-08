# Logging

sculptors reports to the terminal the way 🤗 Diffusers does: progress bars for the work that takes time, and one library logger for everything else.

| What | Shown by default | How to change it |
|---|---|---|
| A bar per sampling, labelled with the stage (`structure`, `shape`, `shape_hr`, `texture`) | Yes | [`~Pipeline.set_progress_bar_config`] on a pipeline |
| A bar over the components while a pipeline loads | Yes | `sculptors.logging.disable_progress_bar()` |
| Warnings: a prompt cut at the text encoder's limit, an image without a usable mask, a missing simplifier | Yes | `set_verbosity_error()` |
| Notes: what each stage found, and the steps of the export with their timings | No | `set_verbosity_info()` |

```py
import sculptors as sc

pipe = sc.Pipeline.from_pretrained("sculptors-community/TRELLIS.2-4B")
# Loading pipeline components: 100%|██████████| 11/11

sc.logging.set_verbosity_info()
mesh = pipe(image=image).meshes[0]
# structure: 100%|██████████| 12/12
# [sculptors] structure: 18,730 occupied voxels on a 32^3 grid
# shape: 100%|██████████| 12/12
# ...
# [sculptors] postprocess: simplify, to 199,908 faces (9.6 s)
```

Notes carry the library's name so that they stand apart from the bars; warnings are plain sentences. Everything goes to stderr.

## Verbosity

The level is set in code or with the `SCULPTORS_VERBOSITY` environment variable, which takes `debug`, `info`, `warning`, `error` or `critical`. The default is `warning`.

```py
sc.logging.set_verbosity_error()             # errors only
sc.logging.disable_progress_bar()            # no bars at all, for a server or a batch job
pipe.set_progress_bar_config(disable=True)   # or only this pipeline's sampling bars
```

The library logger is named `sculptors` and does not pass its records on to the root logger. To send them to your own handlers, add a handler to `sc.logging.get_logger()`.

## In your own pipeline

A module gets its logger with `get_logger(__name__)`, and a denoising loop wraps its timesteps in the pipeline's bar:

```py
from sculptors.utils import logging

logger = logging.get_logger(__name__)

for i, t in enumerate(self.progress_bar(self.scheduler.timesteps, desc="shape")):
    ...
logger.info(f"shape: {num_voxels:,} voxels")
```

## Functions

[[autodoc]] utils.logging.get_logger

[[autodoc]] utils.logging.get_verbosity

[[autodoc]] utils.logging.set_verbosity

[[autodoc]] utils.logging.set_verbosity_debug

[[autodoc]] utils.logging.set_verbosity_info

[[autodoc]] utils.logging.set_verbosity_warning

[[autodoc]] utils.logging.set_verbosity_error

[[autodoc]] utils.logging.enable_progress_bar

[[autodoc]] utils.logging.disable_progress_bar

[[autodoc]] utils.logging.is_progress_bar_enabled
