"""Pipeline base class: components, ``from_pretrained``, device and memory controls.

A pipeline repo is a folder per component plus ``sculptors_index.json``::

    {
      "_class_name": "Trellis2Pipeline",            # what sculptors.Pipeline.from_pretrained builds
      "_sculptors_version": "0.1.0",
      "components": {
        "image_encoder": ["transformers", "Dinov2Model"],      # [library, class], as in diffusers' model_index.json
        "sampler": ["sculptors", "FlowMatchEulerSampler"],
        "background_remover": null                              # optional component that is not shipped
      }
    }

A third item names another repo to load the component from, for weights this repo may not redistribute
(a gated encoder: the user accepts its licence on its own page)::

        "image_encoder": ["transformers", "DINOv3ViTModel", "org/gated-encoder"]

Each pipeline class declares the components it uses and loads only those.
Components may come from ``sculptors``, ``transformers`` or ``diffusers``.
"""

from __future__ import annotations

import contextlib
import importlib
import json
import os
from dataclasses import dataclass, fields
from typing import Any, Dict, List, Optional, Tuple

import torch

from ..utils.hub_utils import HUB_KWARGS, INDEX_NAME, library_version, resolve_repo


@dataclass
class PipelineOutput:
    """Base output object: attribute access, plus ``to_tuple`` for ``return_dict=False``."""

    def to_tuple(self) -> Tuple:
        return tuple(getattr(self, f.name) for f in fields(self))


def _read_index(root: str) -> Dict[str, Any]:
    path = os.path.join(root, INDEX_NAME)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{INDEX_NAME} not found in {root!r}: not a sculptors pipeline repo")
    with open(path) as f:
        return json.load(f)


# Libraries an index may name. A fixed list: the index is downloaded data and must not import arbitrary modules.
COMPONENT_LIBRARIES = ("sculptors", "transformers", "diffusers")


def _resolve_class(entry):
    """Class for an index entry: ``[library, class]``, ``[library, class, repo]``, or a bare class name
    meaning sculptors."""
    library, name = ("sculptors", entry) if isinstance(entry, str) else entry[:2]
    if library not in COMPONENT_LIBRARIES:
        raise ValueError(f"components can only come from {COMPONENT_LIBRARIES}, got {library!r}")
    try:
        module = importlib.import_module(library)
    except ImportError as e:
        raise ImportError(f"this pipeline needs the {library!r} package for {name}: pip install {library}") from e
    cls = getattr(module, name, None)
    if cls is None and library == "sculptors":  # the dummy models and pipelines of the test suite
        cls = getattr(importlib.import_module("sculptors.testing"), name, None)
    if cls is None:
        raise ValueError(f"{name!r} is not a class exported by the installed {library}")
    return library, cls


class Pipeline:
    """Base class of every pipeline.

    Subclasses set ``component_names`` (and ``optional_components``), take those
    names as ``__init__`` arguments and implement ``__call__``.
    """

    component_names: Tuple[str, ...] = ()
    optional_components: Tuple[str, ...] = ()
    task: Optional[str] = None  # set by the task classes below
    output_types: Tuple[str, ...] = ()  # the values ``__call__`` accepts for ``output_type``

    def register_components(self, **components) -> None:
        unknown = set(components) - set(self.component_names)
        if unknown:
            raise ValueError(f"{type(self).__name__} has no components {sorted(unknown)}")
        for name in self.component_names:
            value = components.get(name)
            if value is None and name not in self.optional_components:
                raise ValueError(f"{type(self).__name__} needs the component {name!r}")
            setattr(self, name, value)
        self._offload_device: Optional[torch.device] = None
        self._provenance: Dict[str, Any] = {}

    # -- loading and saving ---------------------------------------------------
    @classmethod
    def from_pretrained(cls, repo: str, *, dtype: Optional[torch.dtype] = None, variant: Optional[str] = None, **kwargs):
        """Load a pipeline from a local folder or a Hub repo.

        Called on ``sculptors.Pipeline`` it builds the class named in the index;
        called on a specific class it loads only that class's components. Any
        component passed as a keyword (``image_encoder=other_pipe.image_encoder``)
        is used as is instead of being loaded. ``dtype="auto"`` loads every model in the precision its
        weights were released for, where the config records one, and in float32 otherwise.
        """
        hub_kwargs = {k: kwargs.pop(k) for k in list(kwargs) if k in HUB_KWARGS}
        if not os.path.isdir(os.fspath(repo)):
            from ..convert import find_converter

            converter = find_converter(repo)
            if converter is not None:  # original-format weights: convert once, then load the result
                repo = converter(repo, **hub_kwargs)
        root = resolve_repo(repo, allow_patterns=[INDEX_NAME], **hub_kwargs)
        index = _read_index(root)
        if cls is Pipeline:
            cls = _resolve_class(index["_class_name"])[1]
        declared: Dict[str, Optional[str]] = index.get("components", {})
        overrides = {k: kwargs.pop(k) for k in list(kwargs) if k in cls.component_names}
        if kwargs:
            raise TypeError(f"unexpected arguments for {cls.__name__}.from_pretrained: {sorted(kwargs)}")
        to_load = [n for n in cls.component_names if n not in overrides and declared.get(n)]
        missing = [n for n in cls.component_names
                   if n not in overrides and not declared.get(n) and n not in cls.optional_components]
        if missing:
            raise ValueError(f"{repo!r} has no component(s) {missing} required by {cls.__name__}; pass them to from_pretrained")
        external = {n: declared[n][2] for n in to_load if not isinstance(declared[n], str) and len(declared[n]) > 2}
        local = [n for n in to_load if n not in external]
        if local and not os.path.isdir(os.path.join(root, local[0])):
            root = resolve_repo(repo, allow_patterns=[INDEX_NAME] + [f"{n}/*" for n in local], **hub_kwargs)
        other_repo = {k: v for k, v in hub_kwargs.items() if k != "revision"}  # the revision is this repo's, not theirs
        components = dict(overrides)
        for name in to_load:
            library, comp_cls = _resolve_class(declared[name])
            if name in external and not (isinstance(comp_cls, type) and issubclass(comp_cls, torch.nn.Module)):
                raise ValueError(f"{name}: only models can be loaded from another repo")
            if library != "sculptors":  # transformers / diffusers models load from their own folder
                # The dtype is applied after loading: the keyword for it differs between transformers versions.
                extra = {"variant": variant} if variant is not None else {}
                if name in external:  # weights only: a repo named by downloaded data must not be unpickled
                    components[name] = comp_cls.from_pretrained(external[name], use_safetensors=True, **other_repo, **extra).eval()
                else:
                    components[name] = comp_cls.from_pretrained(os.path.join(root, name), **extra).eval()
                if dtype is not None and dtype != "auto":
                    components[name] = components[name].to(dtype)
            elif name in external:
                components[name] = comp_cls.from_pretrained(external[name], dtype=dtype, variant=variant, **other_repo)
            elif isinstance(comp_cls, type) and issubclass(comp_cls, Pipeline):
                components[name] = comp_cls.from_pretrained(os.path.join(root, name), dtype=dtype, variant=variant)
            elif isinstance(comp_cls, type) and issubclass(comp_cls, torch.nn.Module):
                components[name] = comp_cls.from_pretrained(root, subfolder=name, dtype=dtype, variant=variant)
            else:
                components[name] = comp_cls.from_pretrained(root, subfolder=name)
        pipe = cls(**components)
        pipe._provenance = {"repo": os.fspath(repo), "pipeline": cls.__name__, "sculptors_version": library_version()}
        return pipe

    def save_pretrained(self, save_directory: str, index_class: Optional[str] = None) -> None:
        """Write every component to its folder and (re)write the index.

        Saving into an existing pipeline repo merges with its index, so a shape
        and a texture pipeline can be saved into one repo. ``index_class`` sets
        the class that ``sculptors.Pipeline.from_pretrained`` builds.
        """
        os.makedirs(save_directory, exist_ok=True)
        path = os.path.join(save_directory, INDEX_NAME)
        index: Dict[str, Any] = {"components": {}}
        if os.path.isfile(path):
            with open(path) as f:
                index = json.load(f)
        index["_class_name"] = index_class or index.get("_class_name") or type(self).__name__
        index["_sculptors_version"] = library_version()
        for name, comp in self.components.items():
            if comp is None:
                index["components"].setdefault(name, None)
                continue
            if not hasattr(comp, "save_pretrained"):
                continue
            comp.save_pretrained(os.path.join(save_directory, name))
            index["components"][name] = [type(comp).__module__.split(".")[0], type(comp).__name__]
        with open(path, "w") as f:
            json.dump(index, f, indent=2)

    # -- components, device, dtype -------------------------------------------
    @property
    def components(self) -> Dict[str, Any]:
        """The raw components (``nn.Module`` s, samplers, processors) by name."""
        return {name: getattr(self, name) for name in self.component_names}

    def _modules(self) -> List[torch.nn.Module]:
        mods: List[torch.nn.Module] = []
        for comp in self.components.values():
            if isinstance(comp, torch.nn.Module):
                mods.append(comp)
            elif isinstance(comp, Pipeline):
                mods.extend(comp._modules())
        return mods

    def to(self, *args, **kwargs) -> "Pipeline":
        """Move every model: ``pipe.to("cuda")``, ``pipe.to(torch.bfloat16)`` or both."""
        for mod in self._modules():
            mod.to(*args, **kwargs)
        device = kwargs.get("device") or next((a for a in args if isinstance(a, (str, torch.device))), None)
        if device is not None:
            self._set_offload(None)
        return self

    @property
    def device(self) -> torch.device:
        """Where inputs are sent: the offload device when offloading, else the first model's device."""
        if self._offload_device is not None:
            return self._offload_device
        mods = self._modules()
        return mods[0].device if mods else torch.device("cpu")

    @property
    def dtype(self) -> torch.dtype:
        mods = self._modules()
        return mods[0].dtype if mods else torch.float32

    def _set_offload(self, device: Optional[torch.device]) -> None:
        self._offload_device = device
        for comp in self.components.values():
            if isinstance(comp, Pipeline):
                comp._set_offload(device)

    def enable_model_cpu_offload(self, device: Optional[str] = None) -> None:
        """Keep models on the CPU and move each to the accelerator only while it runs."""
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        for mod in self._modules():
            mod.to("cpu")
        self._set_offload(torch.device(device))

    @contextlib.contextmanager
    def on_device(self, module: torch.nn.Module):
        """Run a block with ``module`` on the execution device (a no-op unless offloading)."""
        if self._offload_device is None:
            yield module
            return
        module.to(self._offload_device)
        try:
            yield module
        finally:
            module.to("cpu")
            if self._offload_device.type == "cuda":
                torch.cuda.empty_cache()

    def provenance(self, **extra) -> Dict[str, Any]:
        return {**self._provenance, "pipeline": type(self).__name__, "sculptors_version": library_version(), **extra}

    def __repr__(self) -> str:
        comps = ", ".join(f"{k}={type(v).__name__}" for k, v in self.components.items())
        return f"{type(self).__name__}({comps})"


# -- tasks ----------------------------------------------------------------------
# One class per task. They name the task and hold no call logic: as in diffusers, every pipeline writes its own
# explicit ``__call__``, and ``tests/test_pipeline_contract.py`` checks it against the task's signature.
class ImageTo3DPipeline(Pipeline):
    """``pipe(image, *, output_type="mesh", face_count=None, return_dict=True, ...) -> ImageTo3DOutput``."""

    task = "image-to-3d"
    output_types = ("mesh",)


class MeshToMeshPipeline(Pipeline):
    """``pipe(mesh, *, face_count=None, return_dict=True, ...) -> MeshOutput``. Scale and position are kept."""

    task = "mesh-to-mesh"
    output_types = ("mesh",)


class MeshTexturingPipeline(Pipeline):
    """``pipe(mesh, image, *, output_type="mesh", texture_size=2048, return_dict=True, ...) -> MeshOutput``.
    The geometry is returned unchanged, with a material."""

    task = "mesh-texturing"
    output_types = ("mesh",)


# Argument groups of a pipeline's ``__call__``. A pipeline has a group's arguments, all of them, or none.
DENOISING_ARGUMENTS = ("num_inference_steps", "generator", "latents", "callback_on_step_end")  # guidance_scale if trained for it
TEXTURE_ARGUMENTS = ("texture", "texture_size")


def per_stage(value, stages: Tuple[str, ...], name: str, plain: Optional[Tuple[str, ...]] = None) -> Dict[str, Any]:
    """``{stage: value}`` for a ``__call__`` setting that is None (the model's defaults: an empty dict), one value
    (for the stages in ``plain``, all of them by default) or a dict naming stages."""
    if value is None:
        return {}
    if isinstance(value, dict):
        unknown = set(value) - set(stages)
        if unknown:
            raise ValueError(f"{name} names unknown stage(s) {sorted(unknown)}; this pipeline's stages are {list(stages)}")
        return dict(value)
    return {stage: value for stage in (stages if plain is None else plain)}


def per_image(generator, count: int) -> list:
    """One generator per image: a list is used as given, a single generator is shared and consumed in order."""
    if isinstance(generator, (list, tuple)):
        if len(generator) != count:
            raise ValueError(f"got {len(generator)} generators for {count} image(s)")
        return list(generator)
    return [generator] * count
