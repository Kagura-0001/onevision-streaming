"""Model paths, download, loading (with the EOS fix) and one-shot ``ask``."""

from __future__ import annotations

import contextlib
import json
import os
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import OvLocalError, default_model, models_dir
from .device import Runtime, resolve_runtime

# The official generation_config.json lists only <|endoftext|> (248044), but the
# chat template ends each turn with <|im_end|> (248046). Without both, generate()
# never stops. These are fallbacks; the ids are read from the tokenizer first.
EOS_TOKENS = (("<|im_end|>", 248046), ("<|endoftext|>", 248044))

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}


class ModelNotFound(OvLocalError):
    pass


def local_dir_for(repo_id: str) -> Path:
    """``~/.cache/ov-local/models/<name>`` for ``org/<name>``."""
    return models_dir() / repo_id.rstrip("/").split("/")[-1]


def is_downloaded(path: Path) -> bool:
    """config.json plus every safetensors shard named in the index is present."""
    if not (path / "config.json").is_file():
        return False
    index = path / "model.safetensors.index.json"
    if index.is_file():
        try:
            shards = set(json.loads(index.read_text())["weight_map"].values())
        except (OSError, ValueError, KeyError):
            return False
        return all((path / shard).is_file() for shard in shards)
    return any(path.glob("*.safetensors"))


def resolve_model_path(model: str | None = None) -> Path:
    """A local directory, or a repo id already fetched with ``ov-local download``."""
    ref = model or default_model()
    candidate = Path(ref).expanduser()
    if candidate.is_dir():
        if not (candidate / "config.json").is_file():
            raise ModelNotFound(f"{candidate} has no config.json")
        return candidate
    if ref.startswith(("/", ".", "~")):
        raise ModelNotFound(f"model directory not found: {ref}")
    local = local_dir_for(ref)
    if is_downloaded(local):
        return local
    raise ModelNotFound(
        f"model not found: {ref}\n"
        f"run: ov-local download --model {ref}   (add --mirror cn in mainland China)"
    )


def download(repo_id: str | None = None, endpoint: str | None = None) -> Path:
    """Fetch ``repo_id`` into the ov-local model cache with snapshot_download."""
    from huggingface_hub import snapshot_download

    repo_id = repo_id or default_model()
    target = local_dir_for(repo_id)
    target.parent.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id,
        local_dir=str(target),
        endpoint=endpoint or os.environ.get("HF_ENDPOINT") or None,
    )
    return target


def eos_token_ids(tokenizer: Any) -> list[int]:
    """[<|im_end|>, <|endoftext|>] ids from the tokenizer, with known fallbacks."""
    unk = getattr(tokenizer, "unk_token_id", None)
    ids: list[int] = []
    for token, fallback in EOS_TOKENS:
        try:
            tid = tokenizer.convert_tokens_to_ids(token)
        except Exception:
            tid = None
        if not isinstance(tid, int) or isinstance(tid, bool) or tid < 0 or tid == unk:
            tid = fallback
        if tid not in ids:
            ids.append(tid)
    return ids


@dataclass
class Loaded:
    processor: Any
    model: Any
    eos_ids: list[int]
    runtime: Runtime
    path: Path
    load_s: float


@dataclass
class Answer:
    text: str
    input_tokens: int
    new_tokens: int
    prep_s: float
    gen_s: float


@contextlib.contextmanager
def no_remote_code_prompt() -> Iterator[None]:
    """Skip transformers' "run the custom code? [y/N]" prompt while loading.

    The model's processor drops ``trust_remote_code`` before it calls
    ``AutoTokenizer.from_pretrained``, so every load asks the question; in a
    terminal it waits for an answer for up to 15 s. The tokenizer is a stock
    ``Qwen2Tokenizer`` and loads the same once the question is declined or
    times out; a zero timeout takes that path at once. The caller has already
    opted in with ``trust_remote_code=True``.
    """
    try:
        from transformers import dynamic_module_utils as dmu
    except ImportError:
        yield
        return
    saved = getattr(dmu, "TIME_OUT_REMOTE_CODE", None)
    dmu.TIME_OUT_REMOTE_CODE = 0
    try:
        yield
    finally:
        if saved is not None:
            dmu.TIME_OUT_REMOTE_CODE = saved


def load_model(model: str | None = None, runtime: Runtime | None = None) -> Loaded:
    from transformers import AutoModelForImageTextToText, AutoProcessor

    path = resolve_model_path(model)
    runtime = runtime or resolve_runtime()
    t0 = time.time()
    with no_remote_code_prompt():
        processor = AutoProcessor.from_pretrained(str(path), trust_remote_code=True)
    net = AutoModelForImageTextToText.from_pretrained(
        str(path), trust_remote_code=True, **runtime.model_kwargs()
    ).eval()
    eos = eos_token_ids(getattr(processor, "tokenizer", processor))
    return Loaded(processor, net, eos, runtime, path, round(time.time() - t0, 1))


def is_image(path: str | Path) -> bool:
    return Path(str(path)).suffix.lower() in IMAGE_EXTS


def codec_available() -> bool:
    import importlib.util

    return importlib.util.find_spec("codec_video_prep") is not None


def ask(
    loaded: Loaded,
    media: str | Path,
    question: str,
    *,
    max_frames: int | None = None,
    pixels: int | None = None,
    max_new_tokens: int = 256,
    backend: str = "frames",
) -> Answer:
    """Answer one question about a video or image.

    ``backend="frames"`` samples up to ``max_frames`` frames (default 32) at
    ``pixels`` each (default 153664). ``backend="codec"`` builds I+P canvases
    (needs codec-video-prep) with the processor's own defaults; ``max_frames``
    and ``pixels`` override the canvas count and per-canvas budget only when
    given. Images ignore both.
    """
    import torch

    if backend not in ("frames", "codec"):
        raise ValueError("backend must be 'frames' or 'codec'")
    processor, net = loaded.processor, loaded.model
    image = is_image(media)
    if backend == "codec" and not image and not codec_available():
        raise OvLocalError(
            "codec mode needs codec-video-prep; install it with "
            "./install.sh --codec-wheel PATH_OR_URL (frames mode still works)"
        )
    kind = "image" if image else "video"
    messages = [
        {
            "role": "user",
            "content": [{"type": kind}, {"type": "text", "text": question}],
        }
    ]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    t1 = time.time()
    if image:
        from PIL import Image

        with Image.open(media) as img:
            kwargs: dict[str, Any] = {"images": [img.convert("RGB")]}
    elif backend == "codec":
        kwargs = {"videos": [str(media)], "video_backend": "codec"}
        if pixels is not None:
            kwargs["max_pixels"] = pixels
        if max_frames is not None:
            kwargs["codec_config"] = {"target_canvas": max_frames}
    else:
        frame_pixels = pixels if pixels is not None else 153664
        kwargs = {
            "videos": [str(media)],
            "max_frames": max_frames if max_frames is not None else 32,
            "min_pixels": frame_pixels,
            "max_pixels": frame_pixels,
        }
    inputs = processor(text=text, return_tensors="pt", **kwargs).to(net.device)
    t2 = time.time()
    with torch.inference_mode():
        out = net.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=loaded.eos_ids,
        )
    t3 = time.time()
    n_in = int(inputs["input_ids"].shape[1])
    answer = processor.decode(out[0][n_in:], skip_special_tokens=True).strip()
    return Answer(
        answer, n_in, int(out.shape[1]) - n_in, round(t2 - t1, 2), round(t3 - t2, 2)
    )
