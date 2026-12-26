"""Shared helpers: errors, logging, progress reporting and path handling."""

from __future__ import annotations

import logging
import sys
import time
from collections.abc import Callable
from pathlib import Path

VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".avi", ".mkv", ".webm"})

ProgressCallback = Callable[[int, int], None]
"""Called with ``(frames_done, frames_total)``. The total is 0 when unknown."""


class BodhiError(Exception):
    """An expected failure with a message that is meant for the user."""


def get_logger() -> logging.Logger:
    return logging.getLogger("bodhi_unwatermark")


def setup_logging(verbose: bool = False, quiet: bool = False) -> None:
    """Send log messages to stderr at the requested level."""
    level = logging.DEBUG if verbose else logging.WARNING if quiet else logging.INFO
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%H:%M:%S"))
    logger = get_logger()
    logger.handlers[:] = [handler]
    logger.setLevel(level)
    logger.propagate = False


class ProgressLogger:
    """Report per-frame progress.

    A live line is drawn on a terminal. Anywhere else (CI, log files) one log
    message is written for every 10 percent, so logs stay readable.
    """

    def __init__(self, label: str, stream=None, interval: float = 0.1) -> None:
        self.label = label
        self.stream = stream if stream is not None else sys.stderr
        self.live = bool(getattr(self.stream, "isatty", lambda: False)())
        self.interval = interval
        self._started = time.monotonic()
        self._last_draw = 0.0
        self._last_step = 0

    def __call__(self, done: int, total: int) -> None:
        now = time.monotonic()
        if self.live:
            if done != total and now - self._last_draw < self.interval:
                return
            self._last_draw = now
            self.stream.write("\r" + self._describe(done, total, now) + "\x1b[K")
            self.stream.flush()
            return
        step = done * 10 // total if total else done // 100
        if step > self._last_step:
            self._last_step = step
            get_logger().info(self._describe(done, total, now))

    def _describe(self, done: int, total: int, now: float) -> str:
        speed = done / max(now - self._started, 1e-6)
        if not total:
            return f"{self.label}: frame {done} ({speed:.1f} fps)"
        percent = min(100.0, 100.0 * done / total)
        return f"{self.label}: {percent:5.1f}% frame {done}/{total} ({speed:.1f} fps)"

    def close(self) -> None:
        if self.live and self._last_draw:
            self.stream.write("\n")
            self.stream.flush()


def is_video(path: Path) -> bool:
    return path.suffix.lower() in VIDEO_EXTENSIONS


def find_videos(folder: Path, recursive: bool = False) -> list[Path]:
    """Return the supported videos in ``folder`` in a stable order."""
    if not folder.is_dir():
        raise BodhiError(f"Not a folder: {folder}")
    entries = folder.rglob("*") if recursive else folder.iterdir()
    # ".partial" files are our own unfinished outputs from an interrupted run.
    return sorted(p for p in entries if p.is_file() and is_video(p) and ".partial" not in p.name)


def default_output_path(source: Path, suffix: str = "_clean") -> Path:
    return source.with_name(f"{source.stem}{suffix}{source.suffix}")
