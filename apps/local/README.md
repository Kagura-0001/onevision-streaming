# OV Local

**English** | [中文](README_CN.md)

`ov_local` runs [LLaVA-OneVision-2.5-4B-Instruct](https://huggingface.co/lmms-lab-encoder/LLaVA-OneVision-2.5-4B-Instruct) on a single machine without vLLM: a Mac with Apple Silicon (MPS) or a Linux box (CUDA or CPU, x86_64 or aarch64). `install.sh` sets everything up in one command. The `ov-local` command then covers three jobs:

- offline questions about a video or an image (`ov-local ask`);
- streaming alerts and answers over a video (`ov-local stream`, the `transformers` backend of `ov_streaming`);
- an install check (`ov-local doctor`).

Like `apps/voice`, this is an application kept apart from the `ov_streaming` package, with its own `pyproject.toml`. Streaming goes through the public `StreamingEngine` API.

## Install

From the repository root:

```bash
apps/local/install.sh --download        # add --mirror cn in mainland China
source ~/.ov-local/venv/bin/activate
```

The script:

1. creates `~/.ov-local/venv` (with uv when available);
2. installs torch: the CPU wheel on Linux without `nvidia-smi`, PyPI otherwise;
3. installs `ov-streaming[transformers]` from this checkout plus `apps/local`;
4. downloads the model (about 10 GB, only with `--download`);
5. runs `ov-local doctor`.

It is safe to run again.

| Option | |
|---|---|
| `--mirror cn` | pip from mirrors.aliyun.com, model from hf-mirror.com |
| `--codec-wheel FILE\|DIR\|URL` | install codec-video-prep for codec mode; for a folder of wheels, pip picks the one matching this platform and Python |
| `--torch auto\|cpu\|cuda`, `--torch-index URL` | choose the Linux torch build |
| `--vllm` | Linux + CUDA: also install vLLM and the server extras for `ov-local serve` |
| `--venv DIR`, `--python PY` | venv location and base interpreter (3.10–3.13) |

## Use

```bash
ov-local ask demo.mp4 "What happens in this video?" "When does the coach speak?"
ov-local ask demo.mp4 "Describe it segment by segment." --mode codec --json
ov-local stream demo.mp4 --q "0|Tell me when the coach starts talking" \
    --q "90|Who was talking earlier?" --log events.jsonl
ov-local stream demo.mp4 --mode codec --q "0|Tell me when someone scores"
```

`stream` prints each answer with its video time and the wall time, for example `[video 39.0s | wall 25.2s] (response) ...`. `--log` writes every event as JSON lines.

| Command | |
|---|---|
| `ov-local doctor` | Python, torch and device, dependency versions, codec-video-prep self-check, whether the model is downloaded, disk space |
| `ov-local download [--model ID] [--mirror cn]` | fetch the model into `~/.cache/ov-local/models/<name>` (`OV_LOCAL_HOME` moves it) |
| `ov-local ask MEDIA QUESTION... [--mode frames\|codec] [--max-frames N] [--pixels N] [--json]` | in frames mode the defaults are 32 frames × 153 664 pixels; in codec mode the defaults are the model processor's own canvas settings |
| `ov-local stream VIDEO --q "SEC\|TEXT"... [--mode frames\|codec] [--fps 1] [--caption] [--log PATH]` | timed questions; `--caption` turns on continuous narration |
| `ov-local serve [args]` | runs `ov-streaming serve` (vLLM, Linux + CUDA only) |

The device order is cuda > mps > cpu. Override it with `--device/--dtype/--attn`, or with `OV_LOCAL_DEVICE`, `OV_LOCAL_DTYPE` and `OV_LOCAL_ATTN`. `--model` takes a local directory or a Hugging Face repo id (default `$OV_LOCAL_MODEL`).

## Things handled for you

- **Stopping.** The model's `generation_config.json` lists only `<|endoftext|>` (248044) as EOS, but the chat template ends each turn with `<|im_end|>` (248046). With the stock config, the model-card quickstart never stops and keeps repeating after the answer.
  - `ov-local ask` always passes both ids to `generate()`.
  - Streaming is unaffected.
  - A fix for the model repository is proposed in [discussion #3](https://huggingface.co/lmms-lab-encoder/LLaVA-OneVision-2.5-4B-Instruct/discussions/3).
- **No decord.** It has no macOS or aarch64 wheels; the model's video processor falls back to OpenCV.
- **Codec mode.** Codec mode needs `codec-video-prep`. The 0.3.0 wheels on TestPyPI are Linux x86_64 only and need `numpy<2`.
  - The portable build in [YunyaoYan/codec-video-prep#7](https://github.com/YunyaoYan/codec-video-prep/pull/7) covers macOS arm64/x86_64 and Linux x86_64/aarch64, works with NumPy 2, and installs into the same venv. Build its wheels with `scripts/build_macos_wheels.sh` or `scripts/build_linux_wheels.sh`, then pass the folder to `--codec-wheel`.
  - Codec mode also needs `ffprobe`. On macOS with Homebrew, the installer installs ffmpeg.
  - Without codec-video-prep, codec mode reports what is missing; frames mode works as before.

## Measured

LLaVA-OneVision-2.5-4B-Instruct on a MacBook Air (Apple M5, 32 GB, MPS, bf16), with a 120 s 1080p basketball clip:

| | frames | codec (rdo, I+1P) |
|---|---|---|
| model load | 11–19 s | 11–19 s |
| streaming, wall time per 1 s window (median) | 0.46 s | 0.93–1.26 s |
| alert "coach starts talking" (true start 38–39 s) | at 39 s | at 39 s |
| `ask`: "when does the coach talk?" (true 38–82 s) | 40–83 s | 38–82 s |

In codec mode most of the time goes to the model, because each second carries two canvases. The codec preprocessing itself takes about 0.16 s per second of video.

Reaching 96 frames triggers context compaction in frames mode, which paused streaming for about 27 s on this machine.

On CPU (Linux without a GPU, e.g. RK3588 boards) the 4B model runs but is slow; use 16 GB of RAM or more.

## Tests

```bash
pip install -e ".[transformers]" -e "apps/local[test]"
pytest apps/local/tests
```

The tests stub out torch, so they run without the model or a GPU.
