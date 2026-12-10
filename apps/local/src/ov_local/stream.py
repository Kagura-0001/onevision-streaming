"""Streaming video QA over ov-streaming's StreamingEngine.

Questions are timed: ``"SEC|text"`` is asked when the video reaches SEC seconds.
Every model output is printed with its video timestamp and the wall-clock time
since streaming started, and every event can be written to a JSONL log.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import platform
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .config import OvLocalError
from .device import Runtime
from .model import no_remote_code_prompt

FRAMES_LIMITS = (96, 64)  # (max_visual_frames, compact_to_visual_frames) at 1 canvas/s
SHORT_CLIP_S = 180.0  # codec clips shorter than this keep the whole context


def parse_question(spec: str) -> tuple[float, str]:
    """``"12.5|What is on the table?"`` -> ``(12.5, "What is on the table?")``."""
    sec, sep, text = spec.partition("|")
    if not sep:
        raise ValueError(f"question must look like 'SEC|text': {spec!r}")
    try:
        when = float(sec.strip())
    except ValueError:
        raise ValueError(f"bad seconds in question {spec!r}") from None
    if not math.isfinite(when) or when < 0:
        raise ValueError(f"seconds must be >= 0 in question {spec!r}")
    text = text.strip()
    if not text:
        raise ValueError(f"empty question text in {spec!r}")
    return when, text


def pick_backend(requested: str = "auto") -> str:
    """vllm on Linux + CUDA when vllm is importable, otherwise transformers."""
    if requested in ("vllm", "transformers"):
        return requested
    if requested != "auto":
        raise ValueError("backend must be auto, vllm or transformers")
    if (
        sys.platform.startswith("linux")
        and importlib.util.find_spec("vllm") is not None
    ):
        import torch

        if torch.cuda.is_available():
            return "vllm"
    return "transformers"


def probe_duration(source: str) -> float | None:
    """Duration in seconds of a local video file, or None if unknown."""
    if not Path(source).is_file():
        return None
    try:
        import cv2

        cap = cv2.VideoCapture(source)
        try:
            frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            fps = cap.get(cv2.CAP_PROP_FPS)
        finally:
            cap.release()
    except Exception:
        return None
    if fps and fps > 0 and frames and frames > 0:
        return float(frames) / float(fps)
    return None


def session_limits(
    mode: str, duration_s: float | None, p_canvases: int = 1
) -> tuple[int | None, int | None]:
    """(max_visual_frames, compact_to_visual_frames) for the session.

    Codec mode sends 1 + p_canvases canvases per second: short clips keep everything
    (None), longer ones scale the frames-mode limits to cover the same time span.
    """
    if mode == "frames":
        return FRAMES_LIMITS
    if duration_s is not None and duration_s < SHORT_CLIP_S:
        return None, None
    scale = 1 + p_canvases
    return FRAMES_LIMITS[0] * scale, FRAMES_LIMITS[1] * scale


def check_codec(codec_python: str | None) -> None:
    """Fail early with a clear message if codec mode cannot run."""
    if codec_python:
        if not Path(codec_python).is_file():
            raise OvLocalError(f"--codec-python not found: {codec_python}")
        return
    if os.environ.get("OV_STREAMING_CODEC_PYTHON"):
        return
    if importlib.util.find_spec("codec_video_prep") is None:
        raise OvLocalError(
            "codec mode needs codec-video-prep in this environment "
            "(./install.sh --codec-wheel PATH_OR_URL) or "
            "--codec-python /path/to/python; "
            "frames mode works without it"
        )


def _fmt(value: float | None) -> str:
    return "?" if value is None else f"{value:.1f}"


def run_stream(
    model_path: str | Path,
    source: str,
    *,
    questions: list[tuple[float, str]],
    runtime: Runtime,
    mode: str = "frames",
    fps: float = 1.0,
    max_pixels: int = 258048,
    caption: bool = False,
    log_path: str | None = None,
    backend: str = "auto",
    codec_python: str | None = None,
    max_response_tokens: int = 128,
    max_model_len: int = 32768,
    out: Callable[[str], None] = print,
) -> int:
    """Stream ``source`` and print answers. Returns the number of answers."""
    from ov_streaming import CodecConfig, StreamingEngine

    if mode not in ("frames", "codec"):
        raise ValueError("mode must be frames or codec")
    codec = mode == "codec"
    if codec:
        check_codec(codec_python)
    engine_backend = pick_backend(backend)
    p_canvases = 1
    max_frames, compact_to = session_limits(mode, probe_duration(source), p_canvases)

    engine_kwargs: dict[str, Any] = {}
    if engine_backend == "transformers":
        engine_kwargs["model_kwargs"] = runtime.model_kwargs()
    stream_kwargs: dict[str, Any] = {
        "video_backend": mode,
        "questions": questions or None,
    }
    if codec:
        stream_kwargs["codec_config"] = CodecConfig(
            strategy="rdo", pixel_budget=max_pixels, p_canvases=p_canvases
        )
        if codec_python:
            stream_kwargs["codec_python"] = codec_python
    else:
        stream_kwargs["fps"] = fps

    t0 = time.time()
    answers = 0
    log = open(log_path, "w", encoding="utf-8") if log_path else None  # noqa: SIM115
    try:
        with no_remote_code_prompt():
            engine_cm = StreamingEngine(
                str(model_path),
                backend=engine_backend,
                max_model_len=max_model_len,
                max_pixels=max_pixels,
                **engine_kwargs,
            )
        with engine_cm as engine:
            out(f"[load] {time.time() - t0:.1f}s  backend={engine_backend} mode={mode}")
            with engine.session(
                enable=["caption"] if caption else [],
                max_visual_frames=max_frames,
                compact_to_visual_frames=compact_to,
                max_response_tokens=max_response_tokens,
            ) as session:
                start = time.time()
                for ev in session.stream_video(source, **stream_kwargs):
                    wall = round(time.time() - start, 2)
                    if log:
                        log.write(
                            json.dumps(
                                {"wall": wall, **ev.to_dict()}, ensure_ascii=False
                            )
                        )
                        log.write("\n")
                        log.flush()
                    if ev.type == "response.output_text.done":
                        answers += 1
                        out(
                            f"[video {_fmt(ev.timestamp_sec)}s | wall {wall:.1f}s] "
                            f"({ev.control or '-'}) {ev.text}"
                        )
                    elif ev.type == "context.compacted":
                        ts = _fmt(ev.timestamp_sec)
                        out(f"[video {ts}s | wall {wall:.1f}s] context compacted")
                    elif ev.error:
                        out(f"[error] {ev.type}: {ev.error}")
    finally:
        if log:
            log.close()
    out(f"[total] {time.time() - t0:.1f}s on {platform.machine()} ({runtime.device})")
    return answers
