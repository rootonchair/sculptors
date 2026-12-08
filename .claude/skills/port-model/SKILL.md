---
name: port-model
description: Rules for porting a new 3D model into sculptors (reference repo, precision, parity tests, cluster runs). Load before starting or continuing any model port.
---

# Porting a model to sculptors

Rules for every port of a new model. They come from the TriFlow port (December 2026), where breaking them cost hours.

## Before writing code
- Clone the reference repo with its submodules into `../3d_refs/<name>` and read its inference path end to end: the
  entry script, the pre/post-processing it calls, the model classes, and the libraries those use.
- Record the original's inference precision from the code, not from memory: `autocast`/`mixed_precision`, `use_fp16`,
  dtypes of the checkpoints. The pipeline's default (`from_pretrained(dtype="auto")` and direct construction) must be
  that precision; `dtype=torch.float32` gives full precision.
- Never use MeshLib, in the library or in reference scripts (unstable, leaks memory). Do not import an original module
  that imports it. Replace its steps with Open3D, trimesh, SciPy or our own code, and say so in the docs.
- A model's licence does not block a port: re-implement in sculptors' style (as diffusers does) and state the
  weights' licence in the docs and the README table.

- Look for what already exists before building anything: downloaded weights, sources, a built reference environment,
  stubs and launch scripts from earlier work on the same model, on the GPU machine as well as here. Reuse them.

## Writing the port
- Keep the original parameter names and layouts so the checkpoints load strictly; check every name and shape against
  the checkpoint header before anything else.
- Check the known traps first: sparse conv kernel layout and offset order (torchsparse counts x fastest, spconv is
  `(out, k, k, k, in)`); `scatter_reduce(mean)` onto zeros counts the zero (sum / (n + 1)); backend environment
  variables that one submodule reads for another (`SPARSE_BACKEND`); ops that differ on Apple GPUs (`index_add_` of
  millions of rows onto a few is wrong on MPS).

## Parity tests: design them to be cheap
- Compare stage by stage, each stage fed the original's output of the stage before. Store those intermediates in
  the fixtures, including raw network outputs before any normalisation.
- Deterministic non-neural steps (simplification, clustering, remeshing) are checked on small inputs that exercise
  every rule, plus at most one or two real cases of moderate size. Never re-run them on million-face meshes in the
  default suite; put such cases behind an opt-in environment variable.
- Check each thing once: stages that do not depend on the network precision run against one fixture set only.
- Run with `--durations=0` and keep the default suite under 5 minutes per fixture set. Measure before guessing where
  time goes.
- Chaotic steps (an edge collapse whose order flips on rounding) are compared as results (surface distance, face
  count), with bounds set from the original's own spread (e.g. the same code built on another machine).
- Tolerances are measured values with a margin, recorded in the test's docstring, per precision.

## Where to run what
- Unit tests run locally. Parity runs on the cluster GPU the fixtures were made on (CUDA), never on the Mac:
  Apple-GPU rounding and backend bugs would mix into the numbers being judged.
- Dry-run the reference fixture script on one input (one precision, a few steps) before the full job: imports,
  config paths, submodules, backend variables and dtypes fail in the first minute, not after a 20-minute queue.
- To find a failure, run the one failing test or a short script on the stored fixtures, not the whole suite.
- Run a GPU job only when the numbers can change.

## Finishing
- Small scoped commits on `main`, not pushed unless asked. Update the README model table, the docs pages and
  `TODO.md` (local only, it is not tracked) with what is checked and what is not.
