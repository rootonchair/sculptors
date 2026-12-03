# How to add a model

Adding a model means porting its networks, converting its weights, wrapping them in a pipeline that follows a task's contract, and proving the port against the original. TripoSG is the worked example to read alongside this page.

A port has six pieces. Each has a place in the repository.

| Piece | Where | Example |
|---|---|---|
| Models | `sculptors/models/<kind>_<model>.py` | `transformer_triposg.py`, `vae_triposg.py` |
| Processor | `sculptors/pipelines/<model>/image_processing_<model>.py` | `image_processing_triposg.py` |
| Pipeline | `sculptors/pipelines/<model>/pipeline_<model>.py` | `pipeline_triposg.py` |
| Converter | `sculptors/convert/<model>.py` | `convert/triposg.py` |
| Tests | `tests/test_<model>.py` and `tests/parity/` | `test_triposg.py`, `test_triposg_parity.py` |
| Documentation | `docs/source/en/api/` | `api/pipelines/triposg.md` |

## Before you start

- **Check the licences** of the code and of the weights, and of every component the model pulls in, such as its image encoder or its background remover.
- **Run the original** and keep that environment. You will need it to make the fixtures.
- **List its compiled dependencies.** Each needs an implementation in PyTorch, NumPy or SciPy, or an existing one in `sculptors.sparse`, `sculptors.geom` or `sculptors.raster`.

## 1. Port the models

Write each network as a subclass of [`ModelMixin`] whose `__init__` arguments are its config.

- **Keep the original's parameter names and layouts**, so that the released weights load with `strict=True` and no key mapping. This is the single most useful rule: a strict load is the first test of a port.
- **One file per architecture family**, with its building blocks in the file.
- **Record the release precision.** If the original runs some blocks in half precision, list them in `_torso` and store `torso_dtype` in the config, so that `dtype="auto"` reproduces it.
- **Reuse the shared operations.** Sparse convolution and attention are in `sculptors.sparse`; surface extraction, simplification and UV unwrapping in `sculptors.geom`.

## 2. Write the converter

A converter turns the original repository into a pipeline folder. Register it for the original's id, and [`Pipeline.from_pretrained`] will run it on the first load.

```py
from sculptors.convert import converted_cache_dir, register_converter

@register_converter("org/original-model")
def convert(repo_id, **hub_kwargs):
    output_dir = converted_cache_dir(repo_id)
    ...  # write a config per model, link the weight files, write sculptors_index.json last
    return output_dir
```

- It must be deterministic and must not change a tensor.
- Write the index last: its presence marks a finished conversion.
- Accept a local path as the source, for machines without access to the Hub.

## 3. Write the processor

The processor reproduces the original's preprocessing exactly: how the object is cropped, what background it is put on, which resampling filter is used, how it is normalised. Small differences here change the result more than anything else. Compare its output with the original's pixel for pixel before going further.

## 4. Write the pipeline

Subclass the class of the task and write an explicit `__call__`. Read [Tasks and the call contract](tasks) first; the short version:

- The task's inputs first, everything else keyword-only.
- Use the shared names: `num_inference_steps`, `guidance_scale`, `generator`, `latents`, `callback_on_step_end`, `output_type`, `face_count`, `texture`, `texture_size`, `return_dict`.
- Leave out the arguments the model cannot use.
- Declare `component_names`, `optional_components`, `output_types`, and `stages` if the model samples.
- Default every setting to the value the model was released with.
- Return finished meshes in `meshes`, in the common frame.
- Wrap every use of a model in `with self.on_device(model):`, so that model offloading works.
- Write the docstrings in the format of this documentation: `Args`, `Returns`, `Examples`.

Call logic is not shared between pipelines. Copy what you need from the nearest pipeline and adapt it.

## 5. Prove it

Three kinds of test, all required.

**Unit tests** with tiny random models, in `tests/test_<model>.py`. They run without weights and check shapes, the stages, and the behaviour of the call.

**The contract test.** `tests/test_pipeline_contract.py` picks up every exported pipeline class and checks its signature against the task. Export the pipeline from `sculptors/__init__.py` and it is included.

**The parity test**, in `tests/parity`:

1. Write `make_<model>_fixtures.py`, a script that runs the original on five fixed inputs with stored noise and saves the output of every stage.
2. Write `test_<model>_parity.py`, which runs the port on the same inputs and compares stage by stage, each stage fed with the original's output of the stage before.
3. Set the tolerances from measurements: how much the original differs from itself on the test device. Do not pick them to make the test pass.

Read [How models are verified](parity) for what to expect in each precision.

## 6. Document it

- A page in `docs/source/en/api/pipelines`, with the paper, the facts table, usage, what differs from the original, and the measurements with their conditions.
- A page in `docs/source/en/api/models` for each new model class.
- An entry for each in `_toctree.yml`, and a row in the table of supported models.
- State what was not checked.

## Checklist

- [ ] The released weights load strictly, with no key mapping.
- [ ] The processor's output equals the original's.
- [ ] Each model agrees with the original on a single call.
- [ ] The sampling loop agrees from stored noise.
- [ ] The pipeline passes the contract test.
- [ ] Results and gaps are written on the model's page.
