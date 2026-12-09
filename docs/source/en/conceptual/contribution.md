# How to add a model

Adding a model means porting its networks, converting its weights, wrapping them in a pipeline that follows a task's contract, and proving the port against the original. TripoSG is the worked example to read alongside this page.

A port has six pieces. Each has a place in the repository.

| Piece | Where | Example |
|---|---|---|
| Models | `src/sculptors/models/<kinds>/<kind>_<model>.py`, grouped by kind as in 🤗 Diffusers | `transformers/transformer_triposg.py`, `autoencoders/autoencoder_triposg.py` |
| Processors | `src/sculptors/pipelines/<model>/image_processor.py` and `mesh_processor.py`, named without the model as in 🤗 Diffusers | `pipelines/triposg/image_processor.py` |
| Pipeline | `src/sculptors/pipelines/<model>/pipeline_<model>.py` | `pipeline_triposg.py` |
| Conversion script | `scripts/convert_<model>_to_sculptors.py` | `scripts/convert_triposg_to_sculptors.py` |
| Tests | `tests/test_<model>.py` and `tests/parity/` | `test_triposg.py`, `test_triposg_parity.py` |
| Documentation | `docs/source/en/api/` | `api/pipelines/triposg.md` |

## Before you start

- **Check the licences** of the code and of the weights, and of every component the model pulls in, such as its image encoder or its background remover.
- **Run the original** and keep that environment. You will need it to make the fixtures.
- **List its compiled dependencies.** Each needs an implementation in PyTorch, NumPy or SciPy, or an existing one in `sculptors.sparse`, `sculptors.geom` or `sculptors.raster`.

## 1. Port the models

Write each network as a subclass of [`ModelMixin`] whose `__init__` arguments are its config, and decorate `__init__` with [`register_to_config`]. A model without the decorator is refused when its class is defined.

```py
from sculptors import ModelMixin, TransformerOutput, register_to_config

class MyTransformer(ModelMixin):
    @register_to_config
    def __init__(self, in_channels: int = 64, num_layers: int = 12):
        super().__init__()
        ...

    def forward(self, hidden_states, timestep, encoder_hidden_states, return_dict: bool = True):
        sample = ...
        return TransformerOutput(sample) if return_dict else (sample,)
```

- **Return an output object** from `forward`, and from `encode` and `decode` if the model has them, with `return_dict=False` giving a plain tuple. Use the classes listed in the [models overview](../api/models/overview#outputs), or add one that inherits from [`BaseOutput`].

- **Keep the original's parameter names and layouts**, so that the released weights load with `strict=True` and no key mapping. This is the single most useful rule: a strict load is the first test of a port.
- **One file per architecture family**, with its building blocks in the file.
- **Record the release precision.** If the original runs some blocks in half precision, list them in `_torso` and store `torso_dtype` in the config, so that the default `dtype="auto"` reproduces it. If the authors run the whole pipeline in half precision, the image encoder included, also pass `dtype=` to `write_index`.
- **Reuse the shared operations.** Sparse convolution and attention are in `sculptors.sparse`; surface extraction, simplification and UV unwrapping in `sculptors.geom`.

## 2. Write the conversion script

A conversion script turns the original repository into a pipeline folder. It lives in `scripts/`, outside the installed package, as in 🤗 Diffusers, and is run once by whoever publishes the converted weights. [`Pipeline.from_pretrained`] converts nothing at load time.

```py
# scripts/convert_mymodel_to_sculptors.py
from conversion_utils import place, start_conversion, write_index, write_model_config

def convert_mymodel(source, output_dir, **hub_kwargs):
    start_conversion(output_dir)
    ...  # write_model_config per model, place() the weight files
    write_index(output_dir, "MyPipeline", "org/original-model", components)  # last
    return output_dir
```

- It must be deterministic and must not change a tensor.
- Write the index last: its presence marks a finished conversion.
- Accept a local path as the source, for machines without access to the Hub.
- Add the original repository to `ORIGINAL_REPOS` in `sculptors/utils/hub_utils.py`, so that loading it by mistake says where the converted weights and the script are.

## 3. Write the processor

Every model has an image processor and a mesh processor of its own, named after it. The base classes are top-level modules, as in 🤗 Diffusers: `sculptors/image_processor.py` holds [`ImageProcessor`], `sculptors/mesh_processor.py` holds the [`MeshProcessor`] interface and one subclass per kind of decoder output, and `sculptors/processing_utils.py` holds [`ProcessorMixin`]. Subclass [`ImageProcessor`], or the processor of the model yours derives from, and implement `preprocess`: one input or a list in, a [`BatchFeature`] out. For the mesh processor, subclass the one for your decoder's output, [`SDFMeshProcessor`], [`DualGridMeshProcessor`] or [`FlexiCubesMeshProcessor`], or write a new subclass of [`MeshProcessor`] for a new kind of output. [`MeshProcessor`] is an interface: the new class implements `postprocess` whole, including how it reduces the mesh to `face_count`, with the functions of `sculptors.geom`; and `preprocess` if the model takes a mesh. The pipeline builds it in `__init__`, runs its decoders, and passes their output to `mesh_processor.postprocess` with the `output_type` of the call. The processor reproduces the original's preprocessing exactly: how the object is cropped, what background it is put on, which resampling filter is used, how it is normalised. Small differences here change the result more than anything else. Compare its output with the original's pixel for pixel before going further.

## 4. Write the pipeline

Subclass the class of the task and write an explicit `__call__`. Read [Tasks and the call contract](tasks) first; the short version:

- The task's inputs first, everything else keyword-only.
- Use the shared names: `num_inference_steps`, `guidance_scale`, `generator`, `latents`, `callback_on_step_end`, `output_type`, `face_count`, `texture`, `texture_size`, `return_dict`.
- Leave out the arguments the model cannot use.
- The components are the arguments of `__init__`: call `super().__init__()` and pass them to `register_modules`. A pipeline never inherits from another pipeline, as in 🤗 Diffusers: it derives from its task class, and what it shares with another pipeline is copied under a `# Copied from sculptors.<module>.<Class>.<method>` comment, optionally followed by `with Old->New` replacements. `tests/test_copies.py` fails when a copy differs from its source. Name the ones that may be `None` in `_optional_components`.
- Declare `output_types`, and `stages` if the model samples.
- Wrap the timesteps of every denoising loop in `self.progress_bar(..., desc=<stage>)`, and report with the module's logger (`sculptors.utils.logging.get_logger(__name__)`), not with `print` or `warnings.warn`: see [Logging](../api/logging).
- Default every setting to the value the model was released with.
- Return finished meshes in `meshes`, in the common frame.
- Wrap every use of a model in `with self.on_device(model):`, so that model offloading works.
- Write the docstrings in the format of this documentation: `Args`, `Returns`, `Examples`.

Call logic is not shared between pipelines. Copy what you need from the nearest pipeline and adapt it.

## 5. Prove it

Three kinds of test, all required.

**Unit tests** with tiny random models, in `tests/test_<model>.py`. They run without weights and check shapes, the stages, and the behaviour of the call.

**The contract test.** `tests/test_pipeline_contract.py` picks up every exported pipeline class and checks its signature against the task. Export the pipeline from `sculptors/__init__.py` and it is included.

**The shared checks.** Add the pipeline to `tests/dummies.py`: a builder of the pipeline with tiny random components, and the arguments of a fast call (as diffusers' `get_dummy_components` and `get_dummy_inputs`). `tests/test_pipeline_common.py` then runs it through the checks every pipeline must pass: the same generator gives the same result, save and load give the same result, `return_dict=False` is the tuple of the output's fields, a batch matches its items run alone, offload and bfloat16 run, a swapped scheduler is used, the callback receives the noise level from noise to data, and every model, scheduler and processor round-trips through `save_pretrained`. A test fails if an exported model pipeline is missing from the registry. The checks run on the CPU; `SCULPTORS_TEST_DEVICE=cuda` runs them on a GPU.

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
- [ ] The pipeline passes the contract test and the shared checks of `tests/test_pipeline_common.py`.
- [ ] Results and gaps are written on the model's page.
