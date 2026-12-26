# Installation

## 1. FFmpeg

FFmpeg reads and writes the video files. `ffmpeg` and `ffprobe` must be on your `PATH`.

| System | Command |
| --- | --- |
| Ubuntu, Debian | `sudo apt install ffmpeg` |
| macOS | `brew install ffmpeg` |
| Windows | `winget install Gyan.FFmpeg` |

Check it with `ffmpeg -version`.

## 2. The tool

You need Python 3.10 or newer. A virtual environment keeps it apart from other projects:

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install git+https://github.com/BODHEESH/bodhi-watermark-remover.git
bodhi-unwatermark --version
```

To work on the code instead, see [CONTRIBUTING.md](../CONTRIBUTING.md).

## 3. The AI engine (optional)

The `lama` method needs PyTorch, which is a large download:

```bash
pip install "bodhi-unwatermark[ai] @ git+https://github.com/BODHEESH/bodhi-watermark-remover.git"
```

- **PyTorch version.** It has to be older than 2.16. LaMa is published as a TorchScript file, and PyTorch 2.16 removed support for loading those. The command above picks a version that works.
- **GPU.** An NVIDIA GPU is used automatically when PyTorch can see it. If it is not found, install the PyTorch build for your CUDA version from [pytorch.org](https://pytorch.org/get-started/locally/) first. On Apple silicon you can try `--device mps`, which is untested.
- **Model.** The model (about 200 MB) is downloaded the first time you use it, and its checksum is verified. It is stored in `~/.cache/bodhi-unwatermark`. Set `BODHI_CACHE_DIR` to use another folder. To work offline, set `model_path` in a [config file](usage.md#config-files).

## Docker

```bash
git clone https://github.com/BODHEESH/bodhi-watermark-remover.git
cd bodhi-watermark-remover
docker build -f docker/Dockerfile -t bodhi-unwatermark .
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" bodhi-unwatermark remove video.mp4
```

Add `--build-arg EXTRAS="[ai]"` to the build for the AI engine. When you use it, also mount
a folder that you can write to at `/cache`, so that the model is kept between runs:
`-v "$HOME/.cache/bodhi-unwatermark:/cache"`.
