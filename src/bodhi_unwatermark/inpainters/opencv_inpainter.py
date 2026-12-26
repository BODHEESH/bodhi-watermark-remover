"""Classic inpainting from OpenCV. Fast, needs no model and runs on any CPU."""

from __future__ import annotations

import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from .base import Inpainter

_FLAGS = {"telea": cv2.INPAINT_TELEA, "ns": cv2.INPAINT_NS}


class OpenCVInpainter(Inpainter):
    """Telea (``telea``) or Navier-Stokes (``ns``) inpainting."""

    def __init__(self, algorithm: str = "telea", radius: float = 4.0) -> None:
        self._flag = _FLAGS[algorithm]
        self._radius = radius
        self.context = max(16, round(radius * 4))
        workers = min(8, os.cpu_count() or 1)
        self.batch_size = workers * 2
        self._pool = ThreadPoolExecutor(workers)

    def inpaint(self, frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
        return cv2.inpaint(frame, mask, self._radius, self._flag)

    def inpaint_batch(self, frames: Sequence[np.ndarray], mask: np.ndarray) -> list[np.ndarray]:
        # OpenCV releases the GIL, so threads use all cores.
        return list(self._pool.map(lambda frame: self.inpaint(frame, mask), frames))

    def close(self) -> None:
        self._pool.shutdown()
