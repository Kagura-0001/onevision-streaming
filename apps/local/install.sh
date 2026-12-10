#!/usr/bin/env bash
# One-command installer for ov-local (macOS arm64, Linux x86_64/aarch64).
# Installs ov-streaming from this repository plus apps/local into one venv.
#
#   ./install.sh [--mirror cn] [--venv DIR] [--torch auto|cpu|cuda]
#                [--codec-wheel FILE|DIR|URL] [--vllm] [--download] [--python PY]
#
# Safe to run again: it reuses the venv and lets pip skip what is installed.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: ./install.sh [options]
  --mirror cn            use mirrors.aliyun.com for pip and hf-mirror.com for the model
  --venv DIR             virtualenv location (default: ~/.ov-local/venv, or $OV_LOCAL_VENV)
  --torch auto|cpu|cuda  Linux torch build (default auto: cuda if nvidia-smi works)
  --torch-index URL      override the pip index used for torch
  --codec-wheel F|D|URL  also install codec-video-prep (enables codec mode): a wheel
                         file or URL, or a folder of wheels (the one matching this
                         platform and Python is picked)
  --vllm                 also install vllm==0.25.1 (Linux + CUDA; needed for `ov-local serve`)
  --download             download the model (~10 GB) after installing
  --python PY            python to build the venv from (3.10-3.13)
  -h, --help             show this help
EOF
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MIRROR=""
VENV="${OV_LOCAL_VENV:-$HOME/.ov-local/venv}"
TORCH_FLAVOR="auto"
TORCH_INDEX=""
CODEC_WHEEL=""
WITH_VLLM=0
DOWNLOAD=0
PYTHON_BIN=""

while [ "$#" -gt 0 ]; do
  case "$1" in
    --mirror) MIRROR="${2:?--mirror needs a value}"; shift 2 ;;
    --venv) VENV="${2:?--venv needs a value}"; shift 2 ;;
    --torch) TORCH_FLAVOR="${2:?--torch needs a value}"; shift 2 ;;
    --torch-index) TORCH_INDEX="${2:?--torch-index needs a value}"; shift 2 ;;
    --codec-wheel) CODEC_WHEEL="${2:?--codec-wheel needs a value}"; shift 2 ;;
    --vllm) WITH_VLLM=1; shift ;;
    --download) DOWNLOAD=1; shift ;;
    --python) PYTHON_BIN="${2:?--python needs a value}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

say() { printf '\033[1m[ov-local]\033[0m %s\n' "$*"; }
die() { printf '[ov-local] error: %s\n' "$*" >&2; exit 1; }

# -- platform -------------------------------------------------------------------
OS="$(uname -s)"
ARCH="$(uname -m)"
case "$OS/$ARCH" in
  Darwin/arm64) ;;
  Darwin/*) die "macOS needs Apple Silicon (arm64); PyTorch no longer ships Intel Mac wheels" ;;
  Linux/x86_64|Linux/aarch64|Linux/arm64) ;;
  *) die "unsupported platform: $OS/$ARCH" ;;
esac
say "platform: $OS/$ARCH"

REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
[ -f "$SCRIPT_DIR/pyproject.toml" ] && [ -d "$REPO_ROOT/src/ov_streaming" ] \
  || die "run apps/local/install.sh from an onevision-streaming checkout"

# -- mirrors (opt-in) -----------------------------------------------------------
INDEX_ARGS=()
case "$MIRROR" in
  "") ;;
  cn)
    INDEX_ARGS=(--index-url "https://mirrors.aliyun.com/pypi/simple/")
    export HF_ENDPOINT="https://hf-mirror.com"
    say "mirror: pip -> mirrors.aliyun.com, model -> hf-mirror.com"
    ;;
  *) die "unknown mirror: $MIRROR (use: cn)" ;;
esac

if [ "$WITH_VLLM" = 1 ] && [ "$OS" != "Linux" ]; then
  die "--vllm is Linux + CUDA only"
fi

# -- venv -------------------------------------------------------------------------
PY_RANGE=">=3.10,<3.14"
[ "$WITH_VLLM" = 1 ] && PY_RANGE=">=3.10,<3.13"

py_ok() {
  "$1" -c 'import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] < (3, 14) else 1)' \
    >/dev/null 2>&1
}

USE_UV=0
command -v uv >/dev/null 2>&1 && USE_UV=1
VPY="$VENV/bin/python"

if [ -x "$VPY" ] && py_ok "$VPY"; then
  say "reusing venv: $VENV"
elif [ -e "$VENV" ]; then
  die "$VENV exists but is not a usable Python 3.10-3.13 venv; remove it or pass --venv"
else
  mkdir -p "$(dirname "$VENV")"
  if [ "$USE_UV" = 1 ]; then
    say "creating venv with uv: $VENV"
    uv venv --python "${PYTHON_BIN:-$PY_RANGE}" "$VENV"
  else
    if [ -z "$PYTHON_BIN" ]; then
      for cand in python3.12 python3.11 python3.13 python3.10 python3; do
        if command -v "$cand" >/dev/null 2>&1 && py_ok "$cand"; then
          PYTHON_BIN="$cand"
          break
        fi
      done
    fi
    [ -n "$PYTHON_BIN" ] || die "need Python 3.10-3.13 (or install uv: https://docs.astral.sh/uv/)"
    py_ok "$PYTHON_BIN" || die "$PYTHON_BIN is not Python 3.10-3.13"
    say "creating venv with $PYTHON_BIN: $VENV"
    "$PYTHON_BIN" -m venv "$VENV"
  fi
fi

pip_install() {
  if [ "$USE_UV" = 1 ]; then
    uv pip install --python "$VPY" "$@"
  else
    "$VPY" -m pip install "$@"
  fi
}

if [ "$USE_UV" = 0 ]; then
  "$VPY" -m pip install --upgrade pip ${INDEX_ARGS[@]+"${INDEX_ARGS[@]}"}
fi

# -- torch ------------------------------------------------------------------------
TORCH_ARGS=()
if [ "$OS" = "Linux" ]; then
  if [ "$TORCH_FLAVOR" = "auto" ]; then
    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
      TORCH_FLAVOR="cuda"
    else
      TORCH_FLAVOR="cpu"
    fi
  fi
  case "$TORCH_FLAVOR" in
    # PyPI's Linux torch wheels are the CUDA build.
    cuda) TORCH_ARGS=(${INDEX_ARGS[@]+"${INDEX_ARGS[@]}"}) ;;
    # The CPU-only build avoids ~3 GB of CUDA libraries.
    cpu) TORCH_ARGS=(--index-url "https://download.pytorch.org/whl/cpu") ;;
    *) die "--torch must be auto, cpu or cuda" ;;
  esac
  [ "$WITH_VLLM" = 1 ] && [ "$TORCH_FLAVOR" != "cuda" ] && die "--vllm needs a CUDA GPU"
  say "torch build: $TORCH_FLAVOR"
else
  TORCH_ARGS=(${INDEX_ARGS[@]+"${INDEX_ARGS[@]}"})
fi
[ -n "$TORCH_INDEX" ] && TORCH_ARGS=(--index-url "$TORCH_INDEX")

if [ "$WITH_VLLM" = 1 ]; then
  # vllm pins its own torch; let it choose.
  say "installing vllm==0.25.1 (pulls its own torch)"
  pip_install ${INDEX_ARGS[@]+"${INDEX_ARGS[@]}"} "vllm==0.25.1"
else
  say "installing torch + torchvision"
  pip_install ${TORCH_ARGS[@]+"${TORCH_ARGS[@]}"} torch torchvision
fi

# -- package ----------------------------------------------------------------------
OVS_EXTRAS="transformers"
[ "$WITH_VLLM" = 1 ] && OVS_EXTRAS="transformers,vllm,serve"
say "installing ov-streaming ($OVS_EXTRAS) from $REPO_ROOT and ov-local from $SCRIPT_DIR"
pip_install ${INDEX_ARGS[@]+"${INDEX_ARGS[@]}"} "$REPO_ROOT[$OVS_EXTRAS]" "$SCRIPT_DIR"

if [ -n "$CODEC_WHEEL" ]; then
  if [ -d "$CODEC_WHEEL" ]; then
    say "installing codec-video-prep from wheel folder: $CODEC_WHEEL"
    pip_install ${INDEX_ARGS[@]+"${INDEX_ARGS[@]}"} --find-links "$CODEC_WHEEL" "codec-video-prep>=0.3.0"
  else
    say "installing codec wheel: $CODEC_WHEEL"
    pip_install ${INDEX_ARGS[@]+"${INDEX_ARGS[@]}"} "$CODEC_WHEEL"
  fi
  # codec mode (codec-video-prep and ov-streaming) probes videos with ffprobe.
  if ! command -v ffprobe >/dev/null 2>&1; then
    if [ "$OS" = "Darwin" ] && command -v brew >/dev/null 2>&1; then
      say "installing ffmpeg (provides ffprobe) with Homebrew"
      brew install ffmpeg
    else
      say "warning: codec mode needs ffprobe; install ffmpeg, e.g. sudo apt-get install -y ffmpeg"
    fi
  fi
fi

OV_LOCAL="$VENV/bin/ov-local"
if [ "$DOWNLOAD" = 1 ]; then
  if [ "$MIRROR" = "cn" ]; then
    "$OV_LOCAL" download --mirror cn
  else
    "$OV_LOCAL" download
  fi
fi

say "checking install"
"$OV_LOCAL" doctor

say "done. Run:  $OV_LOCAL ask VIDEO \"What happens in this video?\""
