# OV Local

[English](README.md) | **中文**

`ov_local` 让 [LLaVA-OneVision-2.5-4B-Instruct](https://huggingface.co/lmms-lab-encoder/LLaVA-OneVision-2.5-4B-Instruct) 不依赖 vLLM，在单台机器上运行：Apple Silicon 的 Mac（MPS），或 Linux（CUDA 或 CPU，x86_64 或 aarch64 都行）。`install.sh` 一条命令装好，之后 `ov-local` 命令可以做三件事：

- 离线问视频或图片（`ov-local ask`）；
- 对视频做流式提醒和问答（`ov-local stream`，用 `ov_streaming` 的 `transformers` 后端）；
- 检查安装（`ov-local doctor`）。

和 `apps/voice` 一样，这是独立于 `ov_streaming` 包的应用，有自己的 `pyproject.toml`；流式部分只用公开的 `StreamingEngine` 接口。

## 安装

在仓库根目录运行：

```bash
apps/local/install.sh --download        # 中国大陆加 --mirror cn
source ~/.ov-local/venv/bin/activate
```

脚本按顺序做五件事：

1. 建虚拟环境 `~/.ov-local/venv`（有 uv 就用 uv）；
2. 装 torch：Linux 上没有 `nvidia-smi` 时装 CPU 版，其余情况从 PyPI 装；
3. 从本仓库装 `ov-streaming[transformers]` 和 `apps/local`；
4. 下载模型（约 10 GB，只有加 `--download` 时才下载）；
5. 运行 `ov-local doctor`。

重复运行是安全的。

| 选项 | |
|---|---|
| `--mirror cn` | pip 用阿里云镜像，模型从 hf-mirror.com 下载 |
| `--codec-wheel 文件\|文件夹\|网址` | 安装 codec-video-prep 以启用 codec 模式；给文件夹时 pip 会自动挑出匹配本机平台和 Python 的包 |
| `--torch auto\|cpu\|cuda`、`--torch-index URL` | 指定 Linux 上的 torch 版本 |
| `--vllm` | Linux + CUDA：另外安装 vLLM 和服务端依赖，`ov-local serve` 需要 |
| `--venv DIR`、`--python PY` | 虚拟环境位置和基础 Python（3.10–3.13） |

## 使用

```bash
ov-local ask demo.mp4 "视频里发生了什么？" "教练什么时候讲话？"
ov-local ask demo.mp4 "按时间分段描述" --mode codec --json
ov-local stream demo.mp4 --q "0|教练开始讲话时提醒我" --q "90|刚才是谁在讲话？" --log events.jsonl
ov-local stream demo.mp4 --mode codec --q "0|有人得分时提醒我"
```

`stream` 每条回答都带视频时间和实际耗时，例如 `[video 39.0s | wall 25.2s] (response) ...`；`--log` 把每个事件写成一行 JSON。

| 命令 | |
|---|---|
| `ov-local doctor` | 检查 Python、torch 和设备、各依赖版本、codec-video-prep 自检、模型是否已下载、磁盘空间 |
| `ov-local download [--model ID] [--mirror cn]` | 下载模型到 `~/.cache/ov-local/models/<名字>`（可用 `OV_LOCAL_HOME` 改位置） |
| `ov-local ask 文件 问题... [--mode frames\|codec] [--max-frames N] [--pixels N] [--json]` | frames 模式默认 32 帧 × 153 664 像素；codec 模式默认用模型处理器自己的画布设置 |
| `ov-local stream 视频 --q "秒\|问题"... [--mode frames\|codec] [--fps 1] [--caption] [--log PATH]` | 定时提问；`--caption` 开启持续解说 |
| `ov-local serve [参数]` | 调用 `ov-streaming serve`（vLLM，只支持 Linux + CUDA） |

设备优先顺序是 cuda > mps > cpu，可以用 `--device/--dtype/--attn` 或环境变量 `OV_LOCAL_DEVICE`、`OV_LOCAL_DTYPE`、`OV_LOCAL_ATTN` 改。`--model` 可以是本地目录，也可以是 Hugging Face 仓库名（默认取 `$OV_LOCAL_MODEL`）。

## 已经替你处理的问题

- **停不下来。**模型的 `generation_config.json` 只把 `<|endoftext|>`（248044）设成结束符，但对话模板每轮以 `<|im_end|>`（248046）结束。用原配置跑模型卡示例，答完会一直重复下去。
  - `ov-local ask` 每次都把两个 id 一起传给 `generate()`。
  - 流式不受影响。
  - 对模型仓库的修正已提在 [discussion #3](https://huggingface.co/lmms-lab-encoder/LLaVA-OneVision-2.5-4B-Instruct/discussions/3)。
- **不用 decord。**它没有 macOS 和 aarch64 的安装包，模型的视频处理会自动改用 OpenCV。
- **codec 模式。**需要 `codec-video-prep`。测试版 PyPI 上的 0.3.0 只有 Linux x86_64 的包，而且要求 `numpy<2`。
  - [YunyaoYan/codec-video-prep#7](https://github.com/YunyaoYan/codec-video-prep/pull/7) 的可移植版支持 macOS arm64/x86_64 和 Linux x86_64/aarch64，兼容 NumPy 2，可以装进同一个虚拟环境。用它的 `scripts/build_macos_wheels.sh` 或 `scripts/build_linux_wheels.sh` 构建安装包，再把所在文件夹传给 `--codec-wheel`。
  - codec 模式还需要系统里有 `ffprobe`。macOS 上装了 Homebrew 时，安装脚本会自动装 ffmpeg。
  - 没装 codec-video-prep 时，codec 模式会报错说明缺什么，frames 模式照常可用。

## 实测

LLaVA-OneVision-2.5-4B-Instruct，MacBook Air（Apple M5，32 GB，MPS，bf16），一段 120 秒 1080p 篮球视频：

| | frames | codec（rdo，I+1P） |
|---|---|---|
| 模型加载 | 11–19 秒 | 11–19 秒 |
| 流式：处理每 1 秒视频所需时间（中位数） | 0.46 秒 | 0.93–1.26 秒 |
| 提醒“教练开始讲话”（实际 38–39 秒） | 第 39 秒 | 第 39 秒 |
| `ask`：“教练什么时候讲话？”（实际 38–82 秒） | 40–83 秒 | 38–82 秒 |

codec 模式的时间主要花在模型上，因为每秒要处理两张画布；codec 预处理本身每秒视频只要约 0.16 秒。

frames 模式下累计到 96 帧时会压缩上下文，这台机器上流式会因此暂停约 27 秒。

CPU 上（没有 GPU 的 Linux，比如 RK3588 开发板）4B 模型能跑，但很慢，建议内存 16 GB 以上。

## 测试

```bash
pip install -e ".[transformers]" -e "apps/local[test]"
pytest apps/local/tests
```

测试会把 torch 替换成桩，不需要模型或 GPU。
