"""BaseOutput: the base class of everything a pipeline, a model or a scheduler returns."""

from __future__ import annotations

from dataclasses import fields
from typing import Any, Tuple


class BaseOutput:
    """
    Base class of every output: of pipelines, of models and of schedulers.

    An output is a dataclass with one field per kind of result. A field the call was not asked for is `None`; the
    name of a field never depends on the arguments of the call. Fields are read by attribute, by name or by
    position, and every call that returns an output also accepts `return_dict=False` to return a plain tuple.

    Examples:

    ```py
    >>> out = pipe(image=image)
    >>> mesh = out.meshes[0]  # by attribute
    >>> mesh = out["meshes"][0]  # by name
    >>> meshes, *rest = pipe(image=image, return_dict=False)  # or as a tuple, `meshes` first
    ```
    """

    def to_tuple(self) -> Tuple:
        """
        Convert the output to a tuple holding every field, in the order the fields are declared.

        Returns:
            `tuple`: The values of all fields, `None` ones included. This is what a call returns with
            `return_dict=False`.
        """
        return tuple(getattr(self, f.name) for f in fields(self))

    def __getitem__(self, key) -> Any:
        return getattr(self, key) if isinstance(key, str) else self.to_tuple()[key]
