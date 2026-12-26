# BODHI Unwatermark

**Free & open-source AI video watermark remover by BODHI**

[![CI](https://github.com/BODHEESH/bodhi-watermark-remover/actions/workflows/ci.yml/badge.svg)](https://github.com/BODHEESH/bodhi-watermark-remover/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

`bodhi-unwatermark` removes visible logos and text overlays from videos, including
semi-transparent ones. It runs on your own computer: nothing is uploaded, and there is
no account and no limit.

- **Automatic or manual.** Let it find the overlay, or give it a box or a mask image.
- **Two kinds of engine.** Fast OpenCV inpainting by default, and the LaMa AI model if you want better results on detailed backgrounds.
- **Keeps your video intact.** Same resolution, frame rate, colours and audio. Only the masked pixels are repainted.
- **Batch mode.** Clean a whole folder, and resume it if it was interrupted.
- **MP4, MOV, AVI, MKV and WebM.**

## Install

You need Python 3.10 or newer and [FFmpeg](https://ffmpeg.org/download.html).

```bash
pip install git+https://github.com/BODHEESH/bodhi-watermark-remover.git
```

For the optional AI engine:

```bash
pip install "bodhi-unwatermark[ai] @ git+https://github.com/BODHEESH/bodhi-watermark-remover.git"
```

See [docs/installation.md](docs/installation.md) for FFmpeg, Docker and GPU notes.

## Use

```bash
# Find the watermark automatically. Writes video_clean.mp4
bodhi-unwatermark remove video.mp4

# Check what would be removed first
bodhi-unwatermark preview video.mp4 -o preview.png

# Mark it yourself: x,y,width,height in pixels or percent
bodhi-unwatermark remove video.mp4 --bbox 1040,640,220,60
bodhi-unwatermark remove video.mp4 --bbox "80%,88%,18%,9%"

# Use the AI engine
bodhi-unwatermark remove video.mp4 --method lama

# A whole folder
bodhi-unwatermark batch videos/ -o cleaned/
```

All options are described in [docs/usage.md](docs/usage.md).

From Python:

```python
from bodhi_unwatermark import Config, process_video

process_video("video.mp4", "clean.mp4", Config(bbox="1040,640,220,60", method="telea"))
```

## Which engine?

| Method | Speed | Good for |
| --- | --- | --- |
| `telea` (default) | Fast, any CPU | Small marks, and plain or blurred backgrounds |
| `ns` | Fast, any CPU | An alternative to try when `telea` leaves smudges |
| `lama` | Slow on a CPU, a GPU is recommended | Larger marks and textured backgrounds |

Other engines can be plugged in. See [docs/how-it-works.md](docs/how-it-works.md#adding-an-engine).

## What it cannot do

- Inpainting makes a plausible guess at what was behind the mark. It does not recover it. Large marks over detailed, moving content will leave visible traces.
- Automatic detection needs a moving picture. On a locked-off shot, use `--bbox` or `--mask`.
- Marks that move or jump around the frame are not tracked.
- Invisible watermarks such as SynthID are out of scope.

## Responsible use

Use this tool on videos that you own or have permission to edit, and check the terms of the
service that made them. Do not use it to pass off someone else's work as yours, or to
present AI-generated video as real footage. Some places require AI-generated media to stay
labelled, so keep a disclosure where one applies.

## Contributing

Bug reports and pull requests are welcome. Start with [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE). The optional LaMa model is a separate download from the
[LaMa project](https://github.com/advimman/lama), which is under the Apache 2.0 license.
