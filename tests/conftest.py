"""Small synthetic videos, so the tests need no downloads."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

WIDTH, HEIGHT, FPS, FRAMES = 320, 180, 24, 48
WATERMARK_BOX = (217, 144, 80, 26)  # x, y, width, height


def scene(count: int = FRAMES, width: int = WIDTH, height: int = HEIGHT) -> list[np.ndarray]:
    """A smooth random texture that pans, like a moving camera."""
    rng = np.random.default_rng(7)
    noise = rng.integers(0, 256, (height // 12 + 14, width // 12 + 26, 3), np.uint8)
    canvas = cv2.resize(noise, None, fx=12, fy=12, interpolation=cv2.INTER_CUBIC)
    canvas = cv2.convertScaleAbs(canvas, alpha=0.6, beta=20)
    return [canvas[i : i + height, 4 * i : 4 * i + width].copy() for i in range(count)]


def add_watermark(frames: list[np.ndarray], opacity: float = 0.6) -> list[np.ndarray]:
    layer = np.zeros(frames[0].shape[:2], np.uint8)
    cv2.putText(layer, "BODHI", (220, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 255, 2, cv2.LINE_AA)
    alpha = (layer.astype(np.float32) / 255 * opacity)[..., None]
    return [(f * (1 - alpha) + 255 * alpha).round().astype(np.uint8) for f in frames]


def encode(path: Path, frames: list[np.ndarray], *extra: str, audio: str | None = "aac") -> Path:
    height, width = frames[0].shape[:2]
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24"]
    command += ["-s", f"{width}x{height}", "-r", str(FPS), "-i", "pipe:0"]
    if audio:
        command += ["-f", "lavfi", "-i", "sine=frequency=440", "-shortest", "-c:a", audio]
    if "-c:v" not in extra:
        command += ["-c:v", "libx264", "-crf", "12", "-preset", "veryfast"]
    if "-pix_fmt" not in extra:
        command += ["-pix_fmt", "yuv420p"]
    data = b"".join(frame.tobytes() for frame in frames)
    subprocess.run([*command, *extra, str(path)], input=data, check=True)
    return path


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    error = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if error == 0 else float(10 * np.log10(255**2 / error))


@pytest.fixture(scope="session", autouse=True)
def _ffmpeg() -> None:
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        pytest.exit("The tests need ffmpeg and ffprobe on the PATH", returncode=1)


@pytest.fixture(scope="session")
def clean_frames() -> list[np.ndarray]:
    return scene()


@pytest.fixture(scope="session")
def marked_frames(clean_frames) -> list[np.ndarray]:
    return add_watermark(clean_frames)


@pytest.fixture(scope="session")
def marked_video(tmp_path_factory, marked_frames) -> Path:
    return encode(tmp_path_factory.mktemp("video") / "marked.mp4", marked_frames)
