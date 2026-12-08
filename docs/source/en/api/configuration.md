# Configuration

Models, schedulers and processors are all built from the arguments of their `__init__`. [`ConfigMixin`] is their common base: it records those arguments as the `config` of the object, and saves and loads them as one JSON file. It is what makes a component reproducible from a folder. A pipeline is a [`ConfigMixin`] too, as in 🤗 Diffusers: its `config` names the library and the class of each component, recorded by [`~Pipeline.register_modules`].

| Component | Base classes | Config file |
|---|---|---|
| Models | [`ModelMixin`], [`ConfigMixin`] | `config.json`, next to `model.safetensors` |
| Schedulers | [`SchedulerMixin`], [`ConfigMixin`] | `scheduler_config.json` |
| Processors | [`ProcessorMixin`], [`ConfigMixin`] | `preprocessor_config.json` |
| Pipelines | [`Pipeline`], [`ConfigMixin`] | `sculptors_index.json`, which names the components |

A class records its config by decorating `__init__` with [`register_to_config`], as in 🤗 Diffusers:

```py
from sculptors import ConfigMixin, SchedulerMixin, register_to_config

class MyScheduler(SchedulerMixin, ConfigMixin):
    @register_to_config
    def __init__(self, shift: float = 1.0):
        ...
```

The config holds every argument, defaults included. It is a [`FrozenDict`]: read it by key or by attribute, and build a new object to change a value.

```py
import sculptors as sc

scheduler = sc.FlowMatchEulerScheduler(shift=3.0, timestep_scale=1000.0)
scheduler.config
# {'shift': 3.0, 'timestep_scale': 1000.0, 'prediction': 'velocity'}
scheduler.config.shift
# 3.0

scheduler.save_pretrained("my-scheduler")
scheduler = sc.FlowMatchEulerScheduler.from_pretrained("my-scheduler")
heun = sc.FlowMatchHeunScheduler.from_config(scheduler.config)
shifted = sc.FlowMatchEulerScheduler.from_config(scheduler.config, shift=5.0)
```

A saved config also records the class name and the library version, under `_class_name` and `_sculptors_version`.

## ConfigMixin

[[autodoc]] ConfigMixin
    - register_to_config
    - save_config
    - save_pretrained
    - from_pretrained
    - from_config
    - load_config

## register_to_config

[[autodoc]] register_to_config

## FrozenDict

[[autodoc]] FrozenDict
