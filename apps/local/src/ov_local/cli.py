"""``ov-local`` command line: doctor, download, ask, stream, serve."""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from . import __version__
from .config import MIRRORS, OvLocalError, apply_mirror, default_model, models_dir
from .device import ATTNS, DEVICES, DTYPES

SERVE_DEFAULTS = [
    "--renderer",
    "ov25-window",
    "--max-model-len",
    "32768",
    "--mm-processor-kwargs",
    '{"max_pixels":258048}',
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ov-local",
        description="Run LLaVA-OneVision-2.5 locally (community tool, not official).",
    )
    parser.add_argument(
        "--version", action="version", version=f"ov-local {__version__}"
    )
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    model = argparse.ArgumentParser(add_help=False)
    model.add_argument(
        "--model",
        default=None,
        help=f"local dir or HF repo id (default: $OV_LOCAL_MODEL or {default_model()})",
    )
    rt = argparse.ArgumentParser(add_help=False)
    rt.add_argument(
        "--device",
        choices=DEVICES,
        default=None,
        help="default: $OV_LOCAL_DEVICE or auto",
    )
    rt.add_argument(
        "--dtype", choices=DTYPES, default=None, help="default: $OV_LOCAL_DTYPE or auto"
    )
    rt.add_argument(
        "--attn", choices=ATTNS, default=None, help="default: $OV_LOCAL_ATTN or auto"
    )
    mirror = argparse.ArgumentParser(add_help=False)
    mirror.add_argument(
        "--mirror",
        choices=["none", *MIRRORS],
        default="none",
        help="cn: download from hf-mirror.com (opt-in)",
    )

    sub.add_parser(
        "doctor",
        parents=[model, rt],
        help="check python/torch/device/packages/model/disk",
    )
    sub.add_parser(
        "download",
        parents=[model, mirror],
        help="download the model into ~/.cache/ov-local/models",
    )

    ask = sub.add_parser(
        "ask", parents=[model, rt], help="ask questions about a video or image"
    )
    ask.add_argument("media", help="video or image file")
    ask.add_argument("questions", nargs="+", help="one or more questions")
    ask.add_argument("--mode", choices=["frames", "codec"], default="frames")
    ask.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="frames (default 32); codec mode: canvas count (default: processor's)",
    )
    ask.add_argument(
        "--pixels",
        type=int,
        default=None,
        help="pixels per frame (default 153664); in codec mode per canvas",
    )
    ask.add_argument("--max-new-tokens", type=int, default=256)
    ask.add_argument(
        "--json", action="store_true", help="print one JSON object per answer"
    )

    st = sub.add_parser("stream", parents=[model, rt], help="streaming QA over a video")
    st.add_argument("video", help="video file or rtsp:// URL")
    st.add_argument(
        "--q",
        action="append",
        default=[],
        metavar="SEC|TEXT",
        help="timed question, e.g. --q '0|Tell me when the door opens' (repeatable)",
    )
    st.add_argument("--mode", choices=["frames", "codec"], default="frames")
    st.add_argument("--fps", type=float, default=1.0, help="frames mode sampling rate")
    st.add_argument("--max-pixels", type=int, default=258048)
    st.add_argument("--caption", action="store_true", help="continuous narration")
    st.add_argument(
        "--log", default=None, metavar="PATH", help="write every event as JSONL"
    )
    st.add_argument(
        "--backend", choices=["auto", "transformers", "vllm"], default="auto"
    )
    st.add_argument(
        "--codec-python",
        default=None,
        metavar="PYTHON",
        help="interpreter with codec-video-prep (default: this one)",
    )
    st.add_argument("--max-response-tokens", type=int, default=128)
    st.add_argument("--max-model-len", type=int, default=32768)

    sv = sub.add_parser(
        "serve",
        parents=[model],
        help="HTTP/SSE server via `ov-streaming serve` (Linux + CUDA + vLLM); "
        "extra args are passed through",
    )
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8011)
    return parser


def parse_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    """Parse argv; unknown arguments are only allowed for ``serve``."""
    parser = build_parser()
    args, extra = parser.parse_known_args(argv)
    if extra and extra[0] == "--":
        extra = extra[1:]
    if extra and args.command != "serve":
        parser.error("unrecognized arguments: " + " ".join(extra))
    if args.command == "stream":
        if not args.q and not args.caption:
            parser.error("stream needs at least one --q 'SEC|text' or --caption")
        from .stream import parse_question

        try:
            args.questions = [parse_question(q) for q in args.q]
        except ValueError as error:
            parser.error(str(error))
    return args, extra


def _runtime(args: argparse.Namespace):
    from .device import resolve_runtime

    return resolve_runtime(args.device, args.dtype, args.attn)


# -- doctor -------------------------------------------------------------------


def _version(dist: str) -> str | None:
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return None


def _row(ok: bool | None, name: str, detail: str) -> str:
    mark = {True: "ok  ", False: "FAIL", None: "--  "}[ok]
    return f"[{mark}] {name:<22} {detail}"


def cmd_doctor(args: argparse.Namespace) -> int:
    from .model import is_downloaded, local_dir_for

    rows: list[str] = []
    core_ok = True
    py_ok = sys.version_info >= (3, 10)
    core_ok &= py_ok
    rows.append(
        _row(py_ok, "python", f"{platform.python_version()} ({sys.executable})")
    )
    rows.append(_row(None, "platform", f"{platform.system()} {platform.machine()}"))

    try:
        import torch

        cuda = torch.cuda.is_available()
        mps = bool(
            getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
        )
        gpu = f", {torch.cuda.get_device_name(0)}" if cuda else ""
        rows.append(
            _row(True, "torch", f"{torch.__version__} cuda={cuda}{gpu} mps={mps}")
        )
        try:
            rt = _runtime(args)
            detail = f"device={rt.device} dtype={rt.dtype} attn={rt.attn}"
            rows.append(_row(True, "runtime", detail))
            if rt.device == "cpu":
                rows.append(
                    _row(None, "note", "CPU only: the 4B model works but is slow")
                )
        except ValueError as error:
            core_ok = False
            rows.append(_row(False, "runtime", str(error)))
    except Exception as error:  # ImportError or a broken install
        core_ok = False
        rows.append(_row(False, "torch", f"not importable: {error}"))

    tf = _version("transformers")
    tf_ok = tf is not None and _in_range(tf, (5, 7), (5, 10))
    core_ok &= tf_ok
    rows.append(_row(tf_ok, "transformers", f"{tf or 'missing'} (need >=5.7,<5.10)"))
    for name, dists in (
        ("ov-streaming", ["ov-streaming"]),
        ("opencv", ["opencv-python-headless", "opencv-python"]),
        ("huggingface_hub", ["huggingface_hub"]),
        ("accelerate", ["accelerate"]),
    ):
        ver = next((v for v in map(_version, dists) if v), None)
        core_ok &= ver is not None
        rows.append(_row(ver is not None, name, ver or "missing"))

    codec = _version("codec-video-prep")
    rows.append(
        _row(
            True if codec else None,
            "codec-video-prep",
            codec or "not installed: codec mode off, frames mode works",
        )
    )
    if codec and importlib.util.find_spec("codec_video_prep") is not None:
        try:
            from codec_video_prep.doctor import check

            for name, ok, detail in check():
                rows.append(_row(bool(ok), f"  {name}"[:22], str(detail)))
        except Exception as error:
            rows.append(_row(False, "  codec doctor", str(error)))
    if sys.platform.startswith("linux"):
        rows.append(
            _row(
                None, "flash-attn", _version("flash-attn") or "not installed (optional)"
            )
        )
        rows.append(
            _row(
                None, "vllm", _version("vllm") or "not installed (optional, for serve)"
            )
        )

    from .model import ModelNotFound, resolve_model_path

    ref = args.model or default_model()
    try:
        path = resolve_model_path(args.model)
        rows.append(_row(True, "model", str(path)))
    except ModelNotFound:
        path = local_dir_for(ref)
        partial = " (incomplete)" if path.exists() and not is_downloaded(path) else ""
        rows.append(
            _row(
                None,
                "model",
                f"not downloaded{partial}: ov-local download --model {ref}",
            )
        )
    free = _free_gb(models_dir())
    rows.append(
        _row(
            free is None or free > 12,
            "disk free",
            f"{_fmt_gb(free)} at {models_dir()} (model needs ~10 GB)",
        )
    )
    endpoint = os.environ.get("HF_ENDPOINT")
    rows.append(
        _row(
            None, "HF_ENDPOINT", endpoint or "default (slow in China? use --mirror cn)"
        )
    )

    print("\n".join(rows))
    return 0 if core_ok else 1


def _in_range(version: str, low: tuple[int, int], high: tuple[int, int]) -> bool:
    parts = []
    for piece in version.split(".")[:2]:
        digits = "".join(ch for ch in piece if ch.isdigit())
        parts.append(int(digits or 0))
    key = tuple(parts + [0] * (2 - len(parts)))
    return low <= key < high


def _free_gb(path: Path) -> float | None:
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        return shutil.disk_usage(probe).free / 1e9
    except OSError:
        return None


def _fmt_gb(value: float | None) -> str:
    return "?" if value is None else f"{value:.0f} GB"


# -- other commands -------------------------------------------------------------


def cmd_download(args: argparse.Namespace) -> int:
    endpoint = apply_mirror(args.mirror)
    if endpoint:
        print(f"[mirror] HF_ENDPOINT={endpoint}")
    from .model import download

    path = download(args.model, endpoint=endpoint)
    print(f"[done] {path}")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    from .model import ask, load_model, resolve_model_path

    if not Path(args.media).is_file():
        print(f"error: file not found: {args.media}", file=sys.stderr)
        return 2
    path = resolve_model_path(args.model)
    loaded = load_model(str(path), _runtime(args))
    rt = loaded.runtime
    print(
        f"[load] {loaded.load_s}s on {rt.device} ({rt.dtype}, {rt.attn})",
        file=sys.stderr,
    )
    for question in args.questions:
        ans = ask(
            loaded,
            args.media,
            question,
            max_frames=args.max_frames,
            pixels=args.pixels,
            max_new_tokens=args.max_new_tokens,
            backend=args.mode,
        )
        if args.json:
            print(
                json.dumps(
                    {
                        "q": question,
                        "a": ans.text,
                        "input_tokens": ans.input_tokens,
                        "new_tokens": ans.new_tokens,
                        "prep_s": ans.prep_s,
                        "gen_s": ans.gen_s,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
        else:
            if len(args.questions) > 1:
                print(f"Q: {question}")
            print(ans.text, flush=True)
            print(
                f"[time] prep {ans.prep_s}s, generate {ans.gen_s}s, "
                f"{ans.input_tokens} in / {ans.new_tokens} out tokens",
                file=sys.stderr,
            )
    return 0


def cmd_stream(args: argparse.Namespace) -> int:
    from .model import resolve_model_path
    from .stream import run_stream

    if "://" not in args.video and not Path(args.video).is_file():
        print(f"error: file not found: {args.video}", file=sys.stderr)
        return 2
    run_stream(
        resolve_model_path(args.model),
        args.video,
        questions=args.questions,
        runtime=_runtime(args),
        mode=args.mode,
        fps=args.fps,
        max_pixels=args.max_pixels,
        caption=args.caption,
        log_path=args.log,
        backend=args.backend,
        codec_python=args.codec_python,
        max_response_tokens=args.max_response_tokens,
        max_model_len=args.max_model_len,
    )
    return 0


def serve_command(model_path: str, host: str, port: int, extra: list[str]) -> list[str]:
    return [
        sys.executable,
        "-m",
        "ov_streaming.serve",
        "serve",
        model_path,
        *SERVE_DEFAULTS,
        "--host",
        host,
        "--port",
        str(port),
        *extra,
    ]


def cmd_serve(args: argparse.Namespace, extra: list[str]) -> int:
    from .model import resolve_model_path

    missing = [
        m for m in ("vllm", "fastapi", "uvicorn") if importlib.util.find_spec(m) is None
    ]
    if not sys.platform.startswith("linux") or missing:
        print(
            "ov-local serve wraps `ov-streaming serve`, which runs on vLLM "
            "(Linux + CUDA only).\n"
            + (
                f"missing: {', '.join(missing)}; "
                "on Linux+CUDA run ./install.sh --vllm\n"
                if missing
                else ""
            )
            + "On macOS/CPU use `ov-local stream` (transformers backend) instead.",
            file=sys.stderr,
        )
        return 2
    cmd = serve_command(
        str(resolve_model_path(args.model)), args.host, args.port, extra
    )
    print("[serve] " + " ".join(cmd), file=sys.stderr)
    return subprocess.call(cmd)


def main(argv: list[str] | None = None) -> int:
    args, extra = parse_args(argv)
    try:
        if args.command == "doctor":
            return cmd_doctor(args)
        if args.command == "download":
            return cmd_download(args)
        if args.command == "ask":
            return cmd_ask(args)
        if args.command == "stream":
            return cmd_stream(args)
        if args.command == "serve":
            return cmd_serve(args, extra)
    except KeyboardInterrupt:
        return 130
    except ModuleNotFoundError as error:
        if os.environ.get("OV_LOCAL_DEBUG"):
            raise
        print(
            f"error: missing package {error.name!r}; "
            "rerun ./install.sh, then ov-local doctor",
            file=sys.stderr,
        )
        return 1
    except OvLocalError as error:
        # Model not downloaded, codec missing, bad device choice: short message only.
        if os.environ.get("OV_LOCAL_DEBUG"):
            raise
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
