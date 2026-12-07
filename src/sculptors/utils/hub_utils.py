"""Repo resolution: a local folder or a Hub snapshot."""

from __future__ import annotations

import os
from typing import List, Optional

INDEX_NAME = "sculptors_index.json"
HUB_KWARGS = ("revision", "cache_dir", "token", "local_files_only", "force_download")


def resolve_repo(repo: str, allow_patterns: Optional[List[str]] = None, **hub_kwargs) -> str:
    """Local directory for ``repo``: the path itself when it exists, otherwise a Hub snapshot."""
    repo = os.fspath(repo)
    if os.path.isdir(repo):
        return repo
    from huggingface_hub import snapshot_download

    kwargs = {k: v for k, v in hub_kwargs.items() if k in HUB_KWARGS and v is not None}
    return snapshot_download(repo, allow_patterns=allow_patterns, library_name="sculptors", **kwargs)


def library_version() -> str:
    from .. import __version__

    return __version__
