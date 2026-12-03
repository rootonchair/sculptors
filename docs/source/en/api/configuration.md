# Configuration

Samplers and processors are components without weights: they are fully described by the arguments of their `__init__`. [`ConfigMixin`] stores those arguments as a config, and saves and loads them as one JSON file.

| Component | Config file |
|---|---|
| Samplers | `sampler_config.json` |
| Processors | `preprocessor_config.json` |
| Models | `config.json`, handled by [`ModelMixin`] |
| Pipelines | `sculptors_index.json`, handled by [`Pipeline`] |

```py
import sculptors as sc

sampler = sc.FlowMatchEulerSampler(shift=3.0, timestep_scale=1000.0)
sampler.config
# {'shift': 3.0, 'timestep_scale': 1000.0, 'prediction': 'velocity'}

sampler.save_pretrained("my-sampler")
sampler = sc.FlowMatchEulerSampler.from_pretrained("my-sampler")
heun = sc.FlowMatchHeunSampler.from_config(sampler.config)
```

A saved config also records the class name and the library version, under `_class_name` and `_sculptors_version`.

## ConfigMixin

[[autodoc]] configuration_utils.ConfigMixin
    - register_to_config
    - save_pretrained
    - from_pretrained
    - from_config
    - load_config
