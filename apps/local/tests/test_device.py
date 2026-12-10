import importlib.util

import pytest

from ov_local import device


def test_auto_prefers_cuda(fake_torch):
    fake_torch(cuda=True, mps=True)
    assert device.pick_device() == "cuda"


def test_auto_mps_then_cpu(fake_torch):
    fake_torch(mps=True)
    assert device.pick_device() == "mps"
    fake_torch()
    assert device.pick_device() == "cpu"


def test_env_override_and_flag_wins(fake_torch, monkeypatch):
    fake_torch(cuda=True)
    monkeypatch.setenv("OV_LOCAL_DEVICE", "cpu")
    assert device.pick_device() == "cpu"
    assert device.pick_device("cuda") == "cuda"
    assert device.pick_device("cuda:1") == "cuda:1"


def test_unavailable_or_unknown_device(fake_torch):
    fake_torch()
    with pytest.raises(ValueError):
        device.pick_device("cuda")
    with pytest.raises(ValueError):
        device.pick_device("mps")
    with pytest.raises(ValueError):
        device.pick_device("tpu")


def test_dtype(fake_torch, monkeypatch):
    fake_torch(cuda=True, bf16=False)
    assert device.pick_dtype("cuda") == "float16"
    assert device.pick_dtype("mps") == "bfloat16"
    monkeypatch.setattr(device, "cpu_supports_bf16", lambda: True)
    assert device.pick_dtype("cpu") == "bfloat16"
    monkeypatch.setattr(device, "cpu_supports_bf16", lambda: False)
    assert device.pick_dtype("cpu") == "float32"
    assert device.pick_dtype("cpu", "bfloat16") == "bfloat16"


def test_attn(fake_torch, monkeypatch):
    real = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a: object() if name == "flash_attn" else real(name, *a),
    )
    assert device.pick_attn("cuda") == "flash_attention_2"
    assert device.pick_attn("mps") == "sdpa"
    assert device.pick_attn("cpu") == "sdpa"
    assert device.pick_attn("cuda", "sdpa") == "sdpa"
    with pytest.raises(ValueError):
        device.pick_attn("mps", "flash_attention_2")


def test_attn_without_flash(fake_torch, monkeypatch):
    real = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a: None if name == "flash_attn" else real(name, *a),
    )
    assert device.pick_attn("cuda") == "sdpa"


def test_resolve_runtime(fake_torch, monkeypatch):
    fake_torch(mps=True)
    rt = device.resolve_runtime()
    assert (rt.device, rt.dtype, rt.attn) == ("mps", "bfloat16", "sdpa")
    assert rt.model_kwargs() == {
        "dtype": "bf16",
        "attn_implementation": "sdpa",
        "device_map": "mps",
    }
