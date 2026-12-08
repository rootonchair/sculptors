"""Logging and progress bars of the library, modelled on ``diffusers.utils.logging``.

Every module gets its logger with ``logger = logging.get_logger(__name__)``. All of them hang under one library
logger, ``sculptors``, which writes to stderr and shows warnings and errors by default. The verbosity is set with
the functions below or with the ``SCULPTORS_VERBOSITY`` environment variable.
"""

from __future__ import annotations

import contextlib
import logging
import os
import sys
import threading
import time
from logging import CRITICAL, DEBUG, ERROR, INFO, WARNING  # noqa: F401
from typing import Optional

from tqdm import auto as tqdm_lib

_lock = threading.Lock()
_handler: Optional[logging.Handler] = None
_progress_bars = True
LEVELS = {"debug": DEBUG, "info": INFO, "warning": WARNING, "error": ERROR, "critical": CRITICAL}
LIBRARY = __name__.split(".")[0]


class _Formatter(logging.Formatter):
    """Progress notes carry the library's name, so that they stand apart from the bars; warnings are plain sentences."""

    def format(self, record: logging.LogRecord) -> str:
        message = record.getMessage()
        return message if record.levelno >= WARNING else f"[{LIBRARY}] {message}"


def _default_level() -> int:
    name = os.environ.get("SCULPTORS_VERBOSITY")
    if name is None:
        return WARNING
    if name.lower() not in LEVELS:
        logging.getLogger().warning(f"Unknown SCULPTORS_VERBOSITY={name!r}: it must be one of {', '.join(LEVELS)}")
        return WARNING
    return LEVELS[name.lower()]


def _library_logger() -> logging.Logger:
    global _handler
    logger = logging.getLogger(LIBRARY)
    with _lock:
        if _handler is None:
            _handler = logging.StreamHandler(sys.stderr)
            _handler.setFormatter(_Formatter())
            logger.addHandler(_handler)
            logger.setLevel(_default_level())
            logger.propagate = False
    return logger


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """
    Return the logger of a module of the library.

    Args:
        name (`str`, *optional*):
            The name of the module, usually `__name__`. Defaults to the library's own logger.

    Returns:
        `logging.Logger`: A logger under `sculptors`, which decides what is shown.
    """
    _library_logger()
    return logging.getLogger(name or LIBRARY)


def get_verbosity() -> int:
    """
    Return the level the library logs at.

    Returns:
        `int`: One of `sculptors.utils.logging.DEBUG`, `INFO`, `WARNING`, `ERROR` and `CRITICAL`.
    """
    return _library_logger().getEffectiveLevel()


def set_verbosity(verbosity: int) -> None:
    """
    Set the level the library logs at.

    Args:
        verbosity (`int`):
            One of `sculptors.utils.logging.DEBUG`, `INFO`, `WARNING`, `ERROR` and `CRITICAL`.
    """
    _library_logger().setLevel(verbosity)


def set_verbosity_debug() -> None:
    """Show everything."""
    set_verbosity(DEBUG)


def set_verbosity_info() -> None:
    """Also show progress notes: what each stage found, and the steps of the export with their timings."""
    set_verbosity(INFO)


def set_verbosity_warning() -> None:
    """Show warnings and errors. This is the default."""
    set_verbosity(WARNING)


def set_verbosity_error() -> None:
    """Show errors only."""
    set_verbosity(ERROR)


def enable_progress_bar() -> None:
    """Show the progress bars of the library: the loading bar and the bars of the samplings."""
    global _progress_bars
    _progress_bars = True


def disable_progress_bar() -> None:
    """Hide every progress bar of the library, whatever a pipeline's own configuration says."""
    global _progress_bars
    _progress_bars = False


def is_progress_bar_enabled() -> bool:
    """
    Whether progress bars are shown.

    Returns:
        `bool`: `False` after [`~utils.logging.disable_progress_bar`].
    """
    return _progress_bars


def tqdm(*args, **kwargs):
    """A tqdm bar that [`~utils.logging.disable_progress_bar`] turns off."""
    if not _progress_bars:
        kwargs["disable"] = True
    return tqdm_lib.tqdm(*args, **kwargs)


@contextlib.contextmanager
def log_step(logger: logging.Logger, label: str):
    """Log ``label`` with the time the block took, at the info level. The block may set ``note["detail"]`` to add
    what it found, shown before the time."""
    note = {}
    if not logger.isEnabledFor(INFO):
        yield note
        return
    start = time.perf_counter()
    yield note
    detail = f", {note['detail']}" if note.get("detail") else ""
    logger.info(f"{label}{detail} ({time.perf_counter() - start:.1f} s)")
