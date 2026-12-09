"""Pipeline base class: components, ``from_pretrained``, device and memory controls.

A pipeline repo is a folder per component plus ``sculptors_index.json``::

    {
      "_class_name": "Trellis2Pipeline",            # what sculptors.Pipeline.from_pretrained builds
      "_sculptors_version": "0.1.0",
      "components": {
        "image_encoder": ["transformers", "Dinov2Model"],      # [library, class], as in diffusers' model_index.json
        "scheduler": ["sculptors", "FlowMatchEulerScheduler"],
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
import inspect
import json
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import torch

from ..configuration_utils import ConfigMixin
from ..utils import logging
from ..utils.outputs import BaseOutput  # noqa: F401
from ..utils.hub_utils import HUB_KWARGS, INDEX_NAME, ORIGINAL_REPOS, library_version, resolve_repo


logger = logging.get_logger(__name__)


def _read_index(root: str, repo: Optional[str] = None) -> Dict[str, Any]:
    path = os.path.join(root, INDEX_NAME)
    if not os.path.isfile(path):
        hint = ORIGINAL_REPOS.get(str(repo).lower())
        if hint:  # a model's original repository: say where its converted copy and its conversion script are
            raise FileNotFoundError(
                f"{str(repo)!r} is the original repository of the model, not a sculptors pipeline: load {hint[0]!r}, or convert "
                f"the original with scripts/{hint[1]} of the sculptors repository and load the folder it writes")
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


def _config_entry(component) -> List[Optional[str]]:
    """``[library, class]`` of a component, as the index stores it; ``[None, None]`` for one that is absent."""
    if component is None:
        return [None, None]
    return [type(component).__module__.split(".")[0], type(component).__name__]


class Pipeline(ConfigMixin):
    """
    Base class of every pipeline.

    A pipeline bundles the components one task needs (models, a scheduler, a processor) and runs them in one call.
    [`Pipeline`] holds what all pipelines share:

    - loading the components from a folder or a Hub repository, and saving them ([`~Pipeline.from_pretrained`],
      [`~Pipeline.save_pretrained`]);
    - moving the models between devices and precisions ([`~Pipeline.to`]);
    - keeping the models on the CPU and moving each to the accelerator only while it runs
      ([`~Pipeline.enable_model_cpu_offload`]).

    Like models, schedulers and processors it is a [`ConfigMixin`], as in 🤗 Diffusers. Its `config` names the
    library and the class of every component, and is what `sculptors_index.json` stores:

    ```py
    >>> pipe.config.scheduler
    ['sculptors', 'FlowMatchEulerScheduler']
    ```

    It holds no call logic. Every pipeline writes its own `__call__`, as in 🤗 Diffusers, and belongs to a task
    through one of the task classes: [`ImageTo3DPipeline`], [`TextTo3DPipeline`], [`MeshToMeshPipeline`],
    [`MeshTexturingPipeline`]. The `__call__` of the task class defines the signature a pipeline's own `__call__`
    starts with.

    Class attributes:

    - **_optional_components** (`Tuple[str, ...]`) -- The `__init__` arguments that are components and may be
      `None`.
    - **task** (`str`, *optional*) -- The task the pipeline belongs to, set by its task class.
    - **output_types** (`Tuple[str, ...]`) -- The values `__call__` accepts for `output_type`.

    The components of a pipeline are the arguments of its `__init__`, as in 🤗 Diffusers: every argument without
    a default, and the ones named in `_optional_components`. Only these are loaded by
    [`~Pipeline.from_pretrained`]. A subclass calls `super().__init__()`, passes its components to
    [`~Pipeline.register_modules`], and implements `__call__`:

    ```py
    class MyPipeline(ImageTo3DPipeline):
        _optional_components = ("background_remover",)

        def __init__(self, image_processor, image_encoder, transformer, vae, scheduler, background_remover=None):
            super().__init__()
            self.register_modules(image_processor=image_processor, image_encoder=image_encoder, transformer=transformer, vae=vae,
                                  scheduler=scheduler, background_remover=background_remover)
    ```
    """

    config_name = INDEX_NAME
    _optional_components: Tuple[str, ...] = ()
    task: Optional[str] = None  # set by the task classes below
    output_types: Tuple[str, ...] = ()  # the values ``__call__`` accepts for ``output_type``

    def __init__(self):
        self._offload_device: Optional[torch.device] = None
        self._provenance: Dict[str, Any] = {}
        self._released_dtype: Optional[str] = None  # the index's "_dtype": what dtype="auto" casts the image encoder to
        self._progress_bar_config: Dict[str, Any] = {}
        self._interrupt = False
        self.register_to_config()  # filled by register_modules

    @classmethod
    def _get_signature_keys(cls) -> Tuple[List[str], List[str]]:
        """(component names, optional component names) of the pipeline, read from the signature of ``__init__``.

        A component is an argument without a default, or one named in ``_optional_components``."""
        params = inspect.signature(cls.__init__).parameters
        expected = [name for name, p in params.items() if name != "self" and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
                    and (p.default is p.empty or name in cls._optional_components)]
        return expected, [name for name in expected if name in cls._optional_components]

    def register_modules(self, **kwargs) -> None:
        """
        Store components of the pipeline as attributes and record the library and the class of each in `config`.
        Called by the `__init__` of every pipeline, after `super().__init__()`.

        Args:
            kwargs (keyword arguments):
                Components of the pipeline by name. One named in `_optional_components` may be `None`.

        Raises:
            `ValueError`: If a name is not a component of the pipeline, or a required component is `None`.
        """
        if "_offload_device" not in self.__dict__:
            raise RuntimeError(f"{type(self).__name__}.__init__ must call super().__init__() before register_modules")
        expected, optional = self._get_signature_keys()
        unknown = set(kwargs) - set(expected)
        if unknown:
            raise ValueError(f"{type(self).__name__} has no components {sorted(unknown)}")
        for name, value in kwargs.items():
            if value is None and name not in optional:
                raise ValueError(f"{type(self).__name__} needs the component {name!r}")
        self.register_to_config(**{**self.config, **{name: _config_entry(value) for name, value in kwargs.items()}})
        for name, value in kwargs.items():
            object.__setattr__(self, name, value)

    def __setattr__(self, name: str, value: Any) -> None:
        # Replacing a component (``pipe.scheduler = other``) keeps ``config`` in step, as in diffusers.
        if name in self.__dict__.get("config", ()):
            self.register_to_config(**{**self.config, name: _config_entry(value)})
        object.__setattr__(self, name, value)

    @classmethod
    def from_config(cls, config: Dict[str, Any], **overrides):
        """
        Not available for pipelines: the config of a pipeline names its components and does not hold them. Use
        [`~Pipeline.from_pretrained`], or pass the components to the class.
        """
        raise TypeError(f"{cls.__name__} cannot be built from a config; use from_pretrained, or {cls.__name__}(**components)")

    # -- progress ---------------------------------------------------------------
    def progress_bar(self, iterable=None, total: Optional[int] = None, desc: Optional[str] = None):
        """
        Wrap the steps of a sampling in a progress bar, as 🤗 Diffusers does. Pipelines call it in their denoising
        loops with the name of the stage as `desc`.

        Args:
            iterable (`Iterable`, *optional*):
                What the loop runs over, usually the scheduler's timesteps.
            total (`int`, *optional*):
                The number of steps, for a bar that is advanced by hand with `update()`.
            desc (`str`, *optional*):
                The label of the bar: the name of the stage.

        Returns:
            `tqdm.tqdm`: The bar, configured with [`~Pipeline.set_progress_bar_config`]. It is hidden after
            `sculptors.utils.logging.disable_progress_bar()`.
        """
        if iterable is None and total is None:
            raise ValueError("progress_bar needs an iterable or a total")
        config = {"desc": desc, **self._progress_bar_config}
        return logging.tqdm(iterable, total=total, **config) if iterable is not None else logging.tqdm(total=total, **config)

    @property
    def interrupt(self) -> bool:
        """
        `bool`: Whether the running call was asked to stop. Set `pipe._interrupt = True` in a callback, as in 🤗
        Diffusers: the sampling stops after the current step, later samplings are skipped, and the call finishes
        with the latents it has (with `output_type="latent"`, the latents at that step). Every call starts with it
        cleared.
        """
        return self._interrupt

    def set_progress_bar_config(self, **kwargs) -> None:
        """
        Configure the progress bars of the pipeline's samplings.

        Args:
            kwargs (keyword arguments):
                Arguments of `tqdm.tqdm`, such as `disable=True` to hide the bars or `leave=False` to clear each
                bar when its sampling ends. They replace the ones of an earlier call.

        Examples:

        ```py
        >>> pipe.set_progress_bar_config(disable=True)
        ```
        """
        self._progress_bar_config = kwargs

    # -- loading and saving ---------------------------------------------------
    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str, *, dtype: Union[torch.dtype, str, None] = "auto", variant: Optional[str] = None, **kwargs):
        """
        Load a pipeline from a local folder or a Hub repository.

        Called on [`Pipeline`] it builds the class named in the repository's `sculptors_index.json`. Called on a
        specific class it loads only the components that class declares, so a repository holding several stages can
        be loaded partly.

        The repository must be in the sculptors layout. A model's original repository is not: convert it once
        with the matching script in `scripts/` of the sculptors repository, or load a repository that was
        converted already, as in 🤗 Diffusers.

        Args:
            pretrained_model_name_or_path (`str` or `os.PathLike`):
                A local pipeline folder, or the id of a Hub repository in the sculptors layout.
            dtype (`torch.dtype` or `str`, *optional*, defaults to `"auto"`):
                The precision to cast the models to. `"auto"` is the precision the authors run the model in: each
                model in the precision its config records, the image encoder in the one the pipeline's index
                records, and float32 where nothing is recorded. `None` or `torch.float32` loads everything in
                float32, which is the choice for a CPU.
            torch_dtype (`torch.dtype` or `str`, *optional*):
                Another name for `dtype`, the one 🤗 Diffusers uses.
            variant (`str`, *optional*):
                Load `model.<variant>.safetensors` for every model, for example `"fp16"`.
            revision (`str`, *optional*):
                The branch, tag or commit of the Hub repository.
            cache_dir (`str`, *optional*):
                Where Hub downloads are cached.
            token (`str` or `bool`, *optional*):
                The Hub token, needed for gated or private repositories.
            local_files_only (`bool`, *optional*):
                Only use files already in the cache.
            force_download (`bool`, *optional*):
                Download the files again even when they are cached.
            kwargs (remaining keyword arguments, *optional*):
                Components to use in place of the ones in the repository, by name, for example
                `image_encoder=other_pipe.image_encoder`. A component passed this way is not loaded.

        Returns:
            [`Pipeline`]: The pipeline, with every model in evaluation mode on the CPU.

        Raises:
            `FileNotFoundError`: If the folder or repository has no `sculptors_index.json`.
            `ValueError`: If the repository lacks a component the class requires and it was not passed in.
            `TypeError`: If a keyword argument is not a component of the class.

        Examples:

        ```py
        >>> import torch
        >>> import sculptors as sc

        >>> # The class is read from the repository.
        >>> pipe = sc.Pipeline.from_pretrained("sculptors-community/TripoSG", dtype=torch.float16).to("cuda")

        >>> # The precision the weights were released for, and a component shared with another pipeline.
        >>> pipe = sc.Trellis2Pipeline.from_pretrained(
        ...     "sculptors-community/TRELLIS.2-4B", dtype="auto", background_remover=pipe.background_remover
        ... )
        ```
        """
        if "torch_dtype" in kwargs:  # the name 🤗 Diffusers uses
            if dtype != "auto":
                raise TypeError("pass dtype or torch_dtype, not both")
            dtype = kwargs.pop("torch_dtype")
        hub_kwargs = {k: kwargs.pop(k) for k in list(kwargs) if k in HUB_KWARGS}
        repo = pretrained_model_name_or_path
        root = resolve_repo(repo, allow_patterns=[INDEX_NAME], **hub_kwargs)
        index = _read_index(root, repo)
        if cls is Pipeline:
            cls = _resolve_class(index["_class_name"])[1]
        declared: Dict[str, Optional[str]] = index.get("components", {})
        expected, optional = cls._get_signature_keys()
        overrides = {k: kwargs.pop(k) for k in list(kwargs) if k in expected}
        if kwargs:
            raise TypeError(f"unexpected arguments for {cls.__name__}.from_pretrained: {sorted(kwargs)}")
        to_load = [n for n in expected if n not in overrides and declared.get(n)]
        missing = [n for n in expected if n not in overrides and not declared.get(n) and n not in optional]
        if missing:
            raise ValueError(f"{repo!r} has no component(s) {missing} required by {cls.__name__}; pass them to from_pretrained")
        external = {n: declared[n][2] for n in to_load if not isinstance(declared[n], str) and len(declared[n]) > 2}
        local = [n for n in to_load if n not in external]
        if local and not os.path.isdir(os.path.join(root, local[0])):
            root = resolve_repo(repo, allow_patterns=[INDEX_NAME] + [f"{n}/*" for n in local], **hub_kwargs)
        other_repo = {k: v for k, v in hub_kwargs.items() if k != "revision"}  # the revision is this repo's, not theirs
        components = dict(overrides)
        for name in logging.tqdm(to_load, desc="Loading pipeline components"):
            library, comp_cls = _resolve_class(declared[name])
            if name in external and not (isinstance(comp_cls, type) and issubclass(comp_cls, torch.nn.Module)):
                raise ValueError(f"{name}: only models can be loaded from another repo")
            if library != "sculptors":  # transformers / diffusers models load from their own folder
                # "auto": the precision the index records for the components that have no config of ours
                target = index.get("_dtype") if dtype == "auto" else dtype
                extra = {"variant": variant} if variant is not None else {}
                if library == "transformers" and target is not None and isinstance(comp_cls, type) and issubclass(comp_cls, torch.nn.Module):
                    # Loaded in the dtype, as `from_pretrained(dtype=...)` does in the originals: buffers that
                    # transformers keeps in float32 (rotary frequencies) stay so, where a cast afterwards would
                    # round them.
                    extra["dtype"] = getattr(torch, target) if isinstance(target, str) else target
                if name in external:  # weights only: a repo named by downloaded data must not be unpickled
                    components[name] = comp_cls.from_pretrained(external[name], use_safetensors=True, **other_repo, **extra)
                else:
                    components[name] = comp_cls.from_pretrained(os.path.join(root, name), **extra)
                if not isinstance(components[name], torch.nn.Module):  # a tokenizer: nothing to cast
                    continue
                components[name].eval()
                if target is not None and "dtype" not in extra:  # not loaded in it: cast
                    components[name] = components[name].to(getattr(torch, target) if isinstance(target, str) else target)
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
        pipe._released_dtype = index.get("_dtype")  # kept so that save_pretrained writes it back
        pipe._loaded_with_dtype(dtype)
        return pipe

    def _loaded_with_dtype(self, dtype: Union[torch.dtype, str, None]) -> None:
        """Called by `from_pretrained` with its `dtype`, after the components are cast. A pipeline whose precision
        is more than the dtype of its weights (such as autocast) sets it up here."""

    def save_pretrained(self, save_directory: str, index_class: Optional[str] = None, variant: Optional[str] = None) -> None:
        """
        Save every component to its own folder and write `sculptors_index.json`.

        Saving into a folder that already holds a pipeline merges the two indexes, so pipelines sharing components
        can be saved into one folder.

        Args:
            save_directory (`str` or `os.PathLike`):
                The folder to write to. It is created if needed.
            index_class (`str`, *optional*):
                The class [`Pipeline.from_pretrained`] builds from this folder. Defaults to the class already in the
                index, or to the class of this pipeline.
            variant (`str`, *optional*):
                Save the weights of every model as `model.<variant>.safetensors` (for 🤗 Transformers components,
                their own variant naming), for example `"fp16"`; load them with `from_pretrained(variant=...)`.
        """
        os.makedirs(save_directory, exist_ok=True)
        path = os.path.join(save_directory, INDEX_NAME)
        index: Dict[str, Any] = {"components": {}}
        if os.path.isfile(path):
            with open(path) as f:
                index = json.load(f)
        index["_class_name"] = index_class or index.get("_class_name") or type(self).__name__
        index["_sculptors_version"] = library_version()
        if self._released_dtype:
            index["_dtype"] = self._released_dtype
        for name, comp in self.components.items():
            if comp is None:
                index["components"].setdefault(name, None)
                continue
            if not hasattr(comp, "save_pretrained"):
                continue
            if variant is not None and isinstance(comp, torch.nn.Module):
                comp.save_pretrained(os.path.join(save_directory, name), variant=variant)
            else:
                comp.save_pretrained(os.path.join(save_directory, name))
            index["components"][name] = self.config[name]
        with open(path, "w") as f:
            json.dump(index, f, indent=2)

    # -- components, device, dtype -------------------------------------------
    @property
    def components(self) -> Dict[str, Any]:
        """
        `Dict[str, Any]`: The components of the pipeline by name: models, the scheduler, the processor. Use it to build
        another pipeline from the same components without loading them again.

        Examples:

        ```py
        >>> shape_only = sc.Trellis2Pipeline(**{**pipe.components, "texture_decoder": None})
        ```
        """
        return {name: getattr(self, name) for name in self._get_signature_keys()[0]}

    def _modules(self) -> List[torch.nn.Module]:
        mods: List[torch.nn.Module] = []
        for comp in self.components.values():
            if isinstance(comp, torch.nn.Module):
                mods.append(comp)
            elif isinstance(comp, Pipeline):
                mods.extend(comp._modules())
        return mods

    def to(self, *args, **kwargs) -> "Pipeline":
        """
        Move every model of the pipeline to a device, a dtype, or both, as `torch.nn.Module.to` does.

        Moving to a device turns model offloading off.

        Args:
            args, kwargs:
                A device (`str` or `torch.device`), a `torch.dtype`, or both, by position or as `device=` and
                `dtype=`.

        Returns:
            [`Pipeline`]: The pipeline itself.

        Examples:

        ```py
        >>> pipe = pipe.to("cuda")
        >>> pipe = pipe.to("cuda", torch.float16)
        ```
        """
        for mod in self._modules():
            mod.to(*args, **kwargs)
        device = kwargs.get("device") or next((a for a in args if isinstance(a, (str, torch.device))), None)
        if device is not None:
            self._set_offload(None)
        return self

    @property
    def device(self) -> torch.device:
        """
        `torch.device`: The device the pipeline runs on and sends its inputs to: the offload device when model
        offloading is on, otherwise the device of the first model.
        """
        if self._offload_device is not None:
            return self._offload_device
        mods = self._modules()
        return mods[0].device if mods else torch.device("cpu")

    @property
    def dtype(self) -> torch.dtype:
        """
        `torch.dtype`: The dtype of the first model of the pipeline.
        """
        mods = self._modules()
        return mods[0].dtype if mods else torch.float32

    def _set_offload(self, device: Optional[torch.device]) -> None:
        self._offload_device = device
        for comp in self.components.values():
            if isinstance(comp, Pipeline):
                comp._set_offload(device)

    def enable_model_cpu_offload(self, device: Optional[str] = None) -> None:
        """
        Keep the models on the CPU and move each one to the accelerator only while it runs.

        Peak accelerator memory is then that of the largest single model plus its activations, at the cost of moving
        weights back and forth. Use it for pipelines whose models do not fit on the accelerator together, such as
        [`Trellis2Pipeline`] and [`Pixal3DPipeline`]. Call it after setting any extra component such as
        `background_remover`.

        Args:
            device (`str`, *optional*):
                The accelerator to run on. Defaults to `"cuda"` when available, then `"mps"`, then `"cpu"`.

        Examples:

        ```py
        >>> pipe = sc.Pipeline.from_pretrained("sculptors-community/TRELLIS.2-4B", dtype="auto")
        >>> pipe.enable_model_cpu_offload("cuda")
        ```
        """
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        for mod in self._modules():
            mod.to("cpu")
        self._set_offload(torch.device(device))

    @contextlib.contextmanager
    def on_device(self, module: torch.nn.Module):
        """
        Context manager that puts `module` on the execution device for the duration of a block. It does nothing
        unless model offloading is on. Pipelines wrap every use of a model in it.

        Args:
            module (`torch.nn.Module`):
                The model about to run.

        Yields:
            `torch.nn.Module`: The same module, on the execution device.
        """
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
        """
        Where a result came from, for the `metadata` of the meshes a pipeline returns.

        Args:
            extra (keyword arguments, *optional*):
                Further entries to record, such as the settings of the call.

        Returns:
            `Dict[str, Any]`: The repository the pipeline was loaded from, the pipeline class, the library version,
            and `extra`.
        """
        return {**self._provenance, "pipeline": type(self).__name__, "sculptors_version": library_version(), **extra}

    def __repr__(self) -> str:
        comps = ", ".join(f"{k}={type(v).__name__}" for k, v in self.components.items())
        return f"{type(self).__name__}({comps})"


# -- tasks ----------------------------------------------------------------------
# One class per task, as transformers has one pipeline class per task. Each defines the call of its task: the
# inputs, the shared arguments with their defaults, and the output. As in diffusers there is no shared call logic:
# a pipeline overrides ``__call__`` with its own explicit one, which starts with the task's signature, and
# ``tests/test_pipeline_contract.py`` checks every pipeline against the ``__call__`` of its task class.
class ImageTo3DPipeline(Pipeline):
    """
    Base class of the `image-to-3d` task: one or several images in, one finished mesh per image out.

    [`~ImageTo3DPipeline.__call__`] defines the call every pipeline of the task accepts. A pipeline overrides it
    with the same inputs and arguments, followed by the arguments of its kind and of the model itself, all
    keyword-only:

    - Pipelines with a denoising loop add `num_inference_steps`, `guidance_scale`, `generator`, `latents` and
      `callback_on_step_end`, name their samplings in a `stages` attribute and accept `output_type="latent"`.
    - Pipelines with a texture stage add `texture` and `texture_size`.

    An argument a pipeline has no use for is absent from its signature.
    """

    task = "image-to-3d"
    output_types = ("mesh",)

    def __call__(self, image, *, output_type: str = "mesh", face_count: Optional[int] = None, return_dict: bool = True, **kwargs):
        """
        Generate one mesh per image.

        Args:
            image (`PIL.Image.Image`, `np.ndarray`, `torch.Tensor` or a `list` of them):
                The image or images to turn into meshes. The alpha channel of an RGBA image is the object mask;
                other images get one from the `background_remover` component when the pipeline has it.
            output_type (`str`, *optional*, defaults to `"mesh"`):
                `"mesh"` returns finished meshes in `meshes`. The other values, listed in the pipeline's
                `output_types`, stop earlier and fill another field of the output.
            face_count (`int`, *optional*):
                The triangle budget of a finished mesh. `None` means the model's own default.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return an [`ImageTo3DOutput`] instead of a plain tuple.
            kwargs (keyword arguments, *optional*):
                The arguments of the pipeline's kind and of the model, described in the pipeline's own `__call__`.

        Returns:
            [`ImageTo3DOutput`] or `tuple`: With `return_dict=False`, the fields of the output as a tuple,
            `meshes` first. A finished mesh can be passed to [`export_to_glb`] as it is: it lies inside the cube
            `[-1, 1]^3`, y up, and is returned on the CPU.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement __call__")


class ImageTo3DGSPipeline(Pipeline):
    """
    Base class of the `image-to-3dgs` task: one or several images in, one set of 3D Gaussians (a splat) per image
    out.

    [`~ImageTo3DGSPipeline.__call__`] defines the call every pipeline of the task accepts. A pipeline overrides it
    with the same inputs and arguments, followed by the arguments of its kind and of the model itself, all
    keyword-only. Pipelines with a denoising loop add the same arguments as in [`ImageTo3DPipeline`].
    """

    task = "image-to-3dgs"
    output_types = ("gaussians",)

    def __call__(self, image, *, output_type: str = "gaussians", num_gaussians: Optional[int] = None, return_dict: bool = True,
                 **kwargs):
        """
        Generate one set of 3D Gaussians per image.

        Args:
            image (`PIL.Image.Image`, `np.ndarray`, `torch.Tensor` or a `list` of them):
                The image or images to turn into Gaussians. The alpha channel of an RGBA image is the object mask;
                other images get one from the `background_remover` component when the pipeline has it.
            output_type (`str`, *optional*, defaults to `"gaussians"`):
                `"gaussians"` returns the Gaussians in `gaussians`. The other values, listed in the pipeline's
                `output_types`, stop earlier and fill another field of the output.
            num_gaussians (`int`, *optional*):
                The number of Gaussians of each result. `None` means the model's own default.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return an [`ImageTo3DGSOutput`] instead of a plain tuple.
            kwargs (keyword arguments, *optional*):
                The arguments of the pipeline's kind and of the model, described in the pipeline's own `__call__`.

        Returns:
            [`ImageTo3DGSOutput`] or `tuple`: With `return_dict=False`, the fields of the output as a tuple,
            `gaussians` first. The [`Gaussians`] are y up, inside `[-1, 1]^3`, on the CPU, and can be passed to
            [`export_to_ply`] as they are.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement __call__")


class TextTo3DPipeline(Pipeline):
    """
    Base class of the `text-to-3d` task: one or several prompts in, one finished mesh per prompt out.

    [`~TextTo3DPipeline.__call__`] defines the call every pipeline of the task accepts; it is that of
    [`ImageTo3DPipeline`] with `prompt` in place of `image`, and the same argument groups are added in the same
    way. No pipeline implements this task yet.
    """

    task = "text-to-3d"
    output_types = ("mesh",)

    def __call__(self, prompt, *, output_type: str = "mesh", face_count: Optional[int] = None, return_dict: bool = True, **kwargs):
        """
        Generate one mesh per prompt.

        Args:
            prompt (`str` or `List[str]`):
                The prompt or prompts describing the objects to generate.
            output_type (`str`, *optional*, defaults to `"mesh"`):
                `"mesh"` returns finished meshes in `meshes`. The other values, listed in the pipeline's
                `output_types`, stop earlier and fill another field of the output.
            face_count (`int`, *optional*):
                The triangle budget of a finished mesh. `None` means the model's own default.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return a [`TextTo3DOutput`] instead of a plain tuple.
            kwargs (keyword arguments, *optional*):
                The arguments of the pipeline's kind and of the model, described in the pipeline's own `__call__`.

        Returns:
            [`TextTo3DOutput`] or `tuple`: With `return_dict=False`, the fields of the output as a tuple,
            `meshes` first. The meshes are as those of [`ImageTo3DPipeline`].
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement __call__")


class MeshToMeshPipeline(Pipeline):
    """
    Base class of the `mesh-to-mesh` task: a mesh in, a mesh with other faces out. Retopology and simplification
    belong here.

    [`~MeshToMeshPipeline.__call__`] defines the call every pipeline of the task accepts. A pipeline overrides it
    with the same inputs and arguments, followed by its own keyword-only arguments.
    """

    task = "mesh-to-mesh"
    output_types = ("mesh",)

    def __call__(self, mesh, *, face_count: Optional[int] = None, return_dict: bool = True, **kwargs):
        """
        Rebuild the faces of one or several meshes.

        Args:
            mesh ([`Mesh`] or `List[Mesh]`):
                The mesh or meshes to process; one result per input, in order.
            face_count (`int`, *optional*):
                The target number of triangles. `None` means the pipeline's own default.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return a [`MeshOutput`] instead of a plain tuple.
            kwargs (keyword arguments, *optional*):
                The pipeline's own arguments, described in its `__call__`.

        Returns:
            [`MeshOutput`] or `tuple`: With `return_dict=False`, the fields of the output as a tuple, `meshes`
            first. A result keeps the scale and the position of its input. Its faces differ, so UVs and a
            material on the input are not carried over.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement __call__")


class MeshTexturingPipeline(Pipeline):
    """
    Base class of the `mesh-texturing` task: a mesh and a reference image in, the same mesh with a material out.

    [`~MeshTexturingPipeline.__call__`] defines the call every pipeline of the task accepts. A pipeline overrides
    it with the same inputs and arguments, followed by its own keyword-only arguments. No supported model
    implements this task yet: it is exercised by a dummy pipeline in `sculptors.testing`.
    """

    task = "mesh-texturing"
    output_types = ("mesh",)

    def __call__(self, mesh, image, *, output_type: str = "mesh", texture_size: int = 2048, return_dict: bool = True, **kwargs):
        """
        Texture one or several meshes after reference images.

        Args:
            mesh ([`Mesh`] or `List[Mesh]`):
                The mesh or meshes to texture.
            image (`PIL.Image.Image`, `np.ndarray`, `torch.Tensor` or a `list` of them):
                The reference image, or one per mesh.
            output_type (`str`, *optional*, defaults to `"mesh"`):
                `"mesh"` returns the textured meshes in `meshes`. The other values are listed in the pipeline's
                `output_types`.
            texture_size (`int`, *optional*, defaults to 2048):
                The side of the baked textures in pixels.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return a [`MeshOutput`] instead of a plain tuple.
            kwargs (keyword arguments, *optional*):
                The pipeline's own arguments, described in its `__call__`.

        Returns:
            [`MeshOutput`] or `tuple`: With `return_dict=False`, the fields of the output as a tuple, `meshes`
            first. The geometry is returned unchanged; UVs are created when a mesh has none.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement __call__")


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
