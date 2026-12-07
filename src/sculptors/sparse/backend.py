"""Backend registry: one reference implementation per op, optional faster ones.

Every op is registered under a backend name. ``"reference"`` is pure PyTorch and
always present. ``set_backend("auto")`` (the default) picks the highest-priority
backend available for each op; ``set_backend("reference")`` forces the default
for debugging and parity runs.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Tuple

_REGISTRY: Dict[str, Dict[str, Tuple[int, Callable]]] = {}
_ACTIVE = "auto"


def register_op(op: str, backend: str = "reference", priority: int = 0):
    """Decorator registering ``fn`` as the ``backend`` implementation of ``op``."""

    def deco(fn: Callable) -> Callable:
        _REGISTRY.setdefault(op, {})[backend] = (priority, fn)
        return fn

    return deco


def set_backend(name: str) -> None:
    """``"auto"``, ``"reference"``, or the name of a registered accelerated backend."""
    global _ACTIVE
    if name not in ("auto", *available_backends()):
        raise ValueError(f"unknown backend {name!r}; available: {available_backends()}")
    _ACTIVE = name


def get_backend() -> str:
    return _ACTIVE


def available_backends() -> List[str]:
    return sorted({b for impls in _REGISTRY.values() for b in impls})


def get_op(op: str) -> Callable:
    impls = _REGISTRY[op]
    if _ACTIVE != "auto":
        # A backend that lacks this op falls back to the reference implementation.
        return impls.get(_ACTIVE, impls["reference"])[1]
    return max(impls.values(), key=lambda pf: pf[0])[1]


def dispatch(op: str) -> Callable:
    """Public entry point that resolves the backend at call time."""

    def call(*args, **kwargs):
        return get_op(op)(*args, **kwargs)

    call.__name__ = op
    return call
