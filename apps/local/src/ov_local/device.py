"""Pick device, dtype and attention implementation.

Order: explicit argument > environment (OV_LOCAL_DEVICE / OV_LOCAL_DTYPE /
OV_LOCAL_ATTN) > auto.
Auto picks cuda > mps > cpu, bf16 on cuda/mps, bf16 on CPU only if it works there
(else float32), flash_attention_2 on CUDA when flash-attn is importable, else sdpa.
"""

from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass
from typing import Any

from .config import OvLocalError

DEVICES = ("auto", "cuda", "mps", "cpu")
DTYPES = ("auto", "bfloat16", "float16", "float32")
ATTNS = ("auto", "sdpa", "flash_attention_2", "eager")


class DeviceError(OvLocalError, ValueError):
    pass


@dataclass(frozen=True)
class Runtime:
    device: str  # "cuda", "cuda:1", "mps" or "cpu"
    dtype: str  # "bfloat16", "float16" or "float32"
    attn: str  # "sdpa", "flash_attention_2" or "eager"

    def torch_dtype(self) -> Any:
        import torch

        return getattr(torch, self.dtype)

    def model_kwargs(self) -> dict[str, Any]:
        """Keyword arguments for ``from_pretrained``."""
        return {
            "dtype": self.torch_dtype(),
            "attn_implementation": self.attn,
            "device_map": self.device,
        }


def _choice(value: str | None, env: str) -> str:
    return (value or os.environ.get(env) or "auto").strip().lower()


def pick_device(value: str | None = None) -> str:
    choice = _choice(value, "OV_LOCAL_DEVICE")
    base = choice.split(":", 1)[0]
    if base not in DEVICES:
        raise DeviceError(
            f"unknown device {choice!r}; choose from {', '.join(DEVICES)}"
        )
    import torch

    if base == "cuda" and not torch.cuda.is_available():
        raise DeviceError("CUDA requested but torch.cuda.is_available() is False")
    if base == "mps" and not _mps_available(torch):
        raise DeviceError(
            "MPS requested but torch.backends.mps.is_available() is False"
        )
    if choice != "auto":
        return choice
    if torch.cuda.is_available():
        return "cuda"
    if _mps_available(torch):
        return "mps"
    return "cpu"


def _mps_available(torch: Any) -> bool:
    mps = getattr(getattr(torch, "backends", None), "mps", None)
    return bool(mps is not None and mps.is_available())


def cpu_supports_bf16() -> bool:
    """True if a small bf16 matmul runs on this CPU."""
    import torch

    try:
        x = torch.ones(4, 4, dtype=torch.bfloat16)
        return bool(torch.isfinite((x @ x).float()).all())
    except Exception:
        return False


def pick_dtype(device: str, value: str | None = None) -> str:
    choice = _choice(value, "OV_LOCAL_DTYPE")
    if choice not in DTYPES:
        raise DeviceError(f"unknown dtype {choice!r}; choose from {', '.join(DTYPES)}")
    if choice != "auto":
        return choice
    if device.startswith("cuda"):
        import torch

        return "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
    if device == "mps":
        return "bfloat16"
    return "bfloat16" if cpu_supports_bf16() else "float32"


def pick_attn(device: str, value: str | None = None) -> str:
    choice = _choice(value, "OV_LOCAL_ATTN")
    if choice not in ATTNS:
        raise DeviceError(
            f"unknown attention {choice!r}; choose from {', '.join(ATTNS)}"
        )
    if choice == "flash_attention_2" and not device.startswith("cuda"):
        raise DeviceError("flash_attention_2 needs CUDA")
    if choice != "auto":
        return choice
    if device.startswith("cuda") and importlib.util.find_spec("flash_attn") is not None:
        return "flash_attention_2"
    return "sdpa"


def resolve_runtime(
    device: str | None = None, dtype: str | None = None, attn: str | None = None
) -> Runtime:
    dev = pick_device(device)
    return Runtime(device=dev, dtype=pick_dtype(dev, dtype), attn=pick_attn(dev, attn))
