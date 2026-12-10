import os

import pytest

from ov_local import cli, config


def test_ask_args():
    argv = ["ask", "v.mp4", "q1", "q2", "--max-frames", "16", "--mode", "codec"]
    args, extra = cli.parse_args(argv)
    assert args.command == "ask" and extra == []
    assert args.questions == ["q1", "q2"]
    assert args.max_frames == 16 and args.mode == "codec"
    # Unset means "use the default for the mode" (frames: 153664; codec: processor's).
    assert args.pixels is None


def test_stream_args():
    args, _ = cli.parse_args(
        ["stream", "v.mp4", "--q", "0|a", "--q", "5|b", "--log", "e.jsonl"]
    )
    assert args.questions == [(0.0, "a"), (5.0, "b")]
    assert args.mode == "frames" and args.fps == 1.0 and args.log == "e.jsonl"
    args, _ = cli.parse_args(["stream", "v.mp4", "--caption"])
    assert args.questions == [] and args.caption


def test_stream_needs_question_or_caption():
    with pytest.raises(SystemExit):
        cli.parse_args(["stream", "v.mp4"])
    with pytest.raises(SystemExit):
        cli.parse_args(["stream", "v.mp4", "--q", "oops"])


def test_unknown_args_only_for_serve():
    argv = ["serve", "--port", "9000", "--", "--gpu-memory-utilization", "0.8"]
    args, extra = cli.parse_args(argv)
    assert args.port == 9000 and extra == ["--gpu-memory-utilization", "0.8"]
    cmd = cli.serve_command("/m", args.host, args.port, extra)
    assert cmd[-2:] == ["--gpu-memory-utilization", "0.8"]
    assert "ov25-window" in cmd
    with pytest.raises(SystemExit):
        cli.parse_args(["ask", "v.mp4", "q", "--bogus"])


def test_download_mirror(monkeypatch):
    monkeypatch.setenv("HF_ENDPOINT", "x")
    monkeypatch.delenv("HF_ENDPOINT")
    args, _ = cli.parse_args(["download", "--mirror", "cn"])
    assert args.mirror == "cn"
    assert config.apply_mirror("none") is None and "HF_ENDPOINT" not in os.environ
    assert config.apply_mirror("cn") == "https://hf-mirror.com"
    assert os.environ["HF_ENDPOINT"] == "https://hf-mirror.com"


def test_device_flag_choices():
    args, _ = cli.parse_args(
        ["ask", "v.mp4", "q", "--device", "cpu", "--dtype", "float32"]
    )
    assert args.device == "cpu" and args.dtype == "float32"
    with pytest.raises(SystemExit):
        cli.parse_args(["ask", "v.mp4", "q", "--device", "tpu"])


def test_model_path_resolution(tmp_path, monkeypatch):
    from ov_local.model import ModelNotFound, local_dir_for, resolve_model_path

    monkeypatch.setenv("OV_LOCAL_HOME", str(tmp_path))
    repo = "org/Some-Model"
    assert local_dir_for(repo) == tmp_path / "models" / "Some-Model"
    with pytest.raises(ModelNotFound):
        resolve_model_path(repo)
    target = local_dir_for(repo)
    target.mkdir(parents=True)
    (target / "config.json").write_text("{}")
    (target / "model.safetensors.index.json").write_text(
        '{"weight_map": {"a": "s1.safetensors"}}'
    )
    with pytest.raises(ModelNotFound):
        resolve_model_path(repo)  # shard missing
    (target / "s1.safetensors").write_bytes(b"")
    assert resolve_model_path(repo) == target
    assert resolve_model_path(str(target)) == target
