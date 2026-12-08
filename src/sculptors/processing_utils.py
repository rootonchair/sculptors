"""Processor base classes: a model's preprocessing as one loadable object."""

from __future__ import annotations

import json
import os
from typing import Optional

from .configuration_utils import ConfigMixin
from .utils.hub_utils import HUB_KWARGS, resolve_repo


class BatchFeature(dict):
    """
    What a processor returns: a dict whose entries can also be read as attributes.

    Examples:

    ```py
    >>> inputs = processor(images=image)
    >>> inputs.pixel_values.shape, inputs["masks"].shape
    >>> inputs = inputs.to("cuda")
    ```
    """

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as e:
            raise AttributeError(name) from e

    def to(self, *args, **kwargs) -> "BatchFeature":
        """
        Move every tensor of the batch, as `torch.Tensor.to` does.

        Args:
            args, kwargs:
                A device, a dtype, or both.

        Returns:
            [`BatchFeature`]: A new batch with the moved tensors.
        """

        return BatchFeature({k: v.to(*args, **kwargs) if hasattr(v, "to") and not isinstance(v, (list, str)) else v for k, v in self.items()})


class ProcessorMixin(ConfigMixin):
    """
    Base class of every processor, as `BaseImageProcessor` is in 🤗 Transformers.

    A processor turns raw inputs into the tensors a model was trained on. It holds a config and no weights, saved
    as `preprocessor_config.json`. A subclass implements [`~ProcessorMixin.preprocess`], which takes one input or
    a list and returns a [`BatchFeature`]; calling the processor calls it.

    Class attributes:

    - **config_name** (`str`) -- The file the config is saved to, `preprocessor_config.json`.

    Examples:

    ```py
    >>> import sculptors as sc

    >>> processor = sc.AutoProcessor.from_pretrained(folder)
    >>> inputs = processor(images=image)  # the same as processor.preprocess(images=image)
    >>> inputs.pixel_values.shape
    ```
    """

    config_name = "preprocessor_config.json"

    def __call__(self, *args, **kwargs) -> BatchFeature:
        """
        Process one input or a batch: [`~ProcessorMixin.preprocess`].

        Args:
            args, kwargs:
                The arguments of the processor's `preprocess`: `images` for an image processor, `meshes` for a
                mesh processor, and its own settings.

        Returns:
            [`BatchFeature`]: The model inputs.
        """
        return self.preprocess(*args, **kwargs)

    def preprocess(self, *args, **kwargs) -> BatchFeature:
        """
        Process one input or a batch. Implemented by every processor.

        Args:
            args, kwargs:
                The inputs, named `images` by an image processor and `meshes` by a mesh processor, followed by the
                processor's own arguments. Every processor takes `return_tensors`, of which only `"pt"` is
                supported.

        Returns:
            [`BatchFeature`]: The model inputs, batched.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement preprocess")

    @staticmethod
    def _check_return_tensors(return_tensors: Optional[str]) -> None:
        if return_tensors not in (None, "pt"):
            raise ValueError("only return_tensors='pt' is supported")


class AutoProcessor:
    """
    Loads the processor a repository declares, whatever its class.

    Examples:

    ```py
    >>> processor = sc.AutoProcessor.from_pretrained(folder)
    ```
    """

    @staticmethod
    def from_pretrained(pretrained_model_name_or_path: str, subfolder: Optional[str] = None, **kwargs):
        """
        Load a processor from a local folder or a Hub repository. The class is read from the `_class_name` entry of
        its `preprocessor_config.json`.

        Args:
            pretrained_model_name_or_path (`str` or `os.PathLike`):
                A local folder or the id of a Hub repository.
            subfolder (`str`, *optional*):
                The folder holding the config. By default the root of the repository is tried, then `image_processor`.
            kwargs (keyword arguments, *optional*):
                Hub arguments (`revision`, `cache_dir`, `token`, `local_files_only`, `force_download`), and config
                values to override.

        Returns:
            The processor, an instance of the class the config names.

        Raises:
            `FileNotFoundError`: If no `preprocessor_config.json` is found.
            `ValueError`: If the config names a class sculptors does not have.
        """

        import sculptors

        hub_kwargs = {k: kwargs.pop(k) for k in list(kwargs) if k in HUB_KWARGS}
        name = ProcessorMixin.config_name
        root = resolve_repo(pretrained_model_name_or_path, allow_patterns=[name, f"*/{name}"], **hub_kwargs)
        candidates = [subfolder] if subfolder is not None else ["", "image_processor"]
        for sub in candidates:
            path = os.path.join(root, sub, name)
            if os.path.isfile(path):
                with open(path) as f:
                    config = json.load(f)
                cls = getattr(sculptors, config["_class_name"], None)
                if cls is None:
                    raise ValueError(f"unknown processor class {config['_class_name']!r}")
                return cls.from_config(config, **kwargs)
        raise FileNotFoundError(f"no {name} found in {str(pretrained_model_name_or_path)!r}")
