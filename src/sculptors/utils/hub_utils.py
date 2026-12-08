"""Repo resolution: a local folder or a Hub snapshot."""

from __future__ import annotations

import os
from typing import List, Optional

INDEX_NAME = "sculptors_index.json"
HUB_KWARGS = ("revision", "cache_dir", "token", "local_files_only", "force_download")
# Original repositories of the supported models -> (the converted repository, the conversion script). Used only to
# word the error when someone loads an original repository: nothing is converted at load time.
ORIGINAL_REPOS = {
    "vast-ai/triposg": ("sculptors-community/TripoSG", "convert_triposg_to_sculptors.py"),
    "microsoft/trellis.2-4b": ("sculptors-community/TRELLIS.2-4B", "convert_trellis2_to_sculptors.py"),
    "tencentarc/pixal3d": ("sculptors-community/Pixal3D", "convert_pixal3d_to_sculptors.py"),
    "microsoft/trellis-text-xlarge": ("sculptors-community/TRELLIS-text-xlarge", "convert_trellis_text_to_sculptors.py"),
}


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
