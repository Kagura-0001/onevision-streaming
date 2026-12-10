import sys
import types

import pytest


class _FakeTorch(types.ModuleType):
    """Just enough of torch for device selection."""

    def __init__(self, cuda=False, mps=False, bf16=True):
        super().__init__("torch")
        self.bfloat16, self.float16, self.float32 = "bf16", "fp16", "fp32"
        self.cuda = types.SimpleNamespace(
            is_available=lambda: cuda, is_bf16_supported=lambda: bf16
        )
        self.backends = types.SimpleNamespace(
            mps=types.SimpleNamespace(is_available=lambda: mps)
        )


@pytest.fixture
def fake_torch(monkeypatch):
    """Install a fake ``torch`` module: ``fake_torch(cuda=True)``."""
    for name in ("OV_LOCAL_DEVICE", "OV_LOCAL_DTYPE", "OV_LOCAL_ATTN"):
        monkeypatch.delenv(name, raising=False)

    def install(**kwargs):
        module = _FakeTorch(**kwargs)
        monkeypatch.setitem(sys.modules, "torch", module)
        return module

    return install
