"""Defaults, model cache location and opt-in download mirrors."""

from __future__ import annotations

import os
from pathlib import Path


class OvLocalError(Exception):
    """Expected, user-fixable problem; the CLI prints it without a traceback."""


DEFAULT_MODEL = "lmms-lab-encoder/LLaVA-OneVision-2.5-4B-Instruct"

# Opt-in only: nothing here is applied unless the user passes --mirror.
MIRRORS = {
    "cn": {
        "hf_endpoint": "https://hf-mirror.com",
        "pip_index": "https://mirrors.aliyun.com/pypi/simple/",
    },
}


def default_model() -> str:
    return os.environ.get("OV_LOCAL_MODEL") or DEFAULT_MODEL


def models_dir() -> Path:
    """``$OV_LOCAL_HOME/models``, default ``~/.cache/ov-local/models``."""
    home = os.environ.get("OV_LOCAL_HOME") or "~/.cache/ov-local"
    return Path(home).expanduser() / "models"


def apply_mirror(name: str | None) -> str | None:
    """Set HF_ENDPOINT for the named mirror and return it (None = no mirror)."""
    if not name or name == "none":
        return None
    if name not in MIRRORS:
        raise OvLocalError(
            f"unknown mirror {name!r}; choose from: none, {', '.join(MIRRORS)}"
        )
    endpoint = MIRRORS[name]["hf_endpoint"]
    os.environ["HF_ENDPOINT"] = endpoint
    return endpoint
