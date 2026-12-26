"""The interface that every inpainting engine implements."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np


class Inpainter(ABC):
    """Rebuilds masked pixels.

    Image models implement :meth:`inpaint`. Video models such as ProPainter can
    override :meth:`inpaint_batch` to use several neighbouring frames, and raise
    :attr:`batch_size` to receive longer runs of frames.
    """

    #: Number of consecutive frames handed to :meth:`inpaint_batch`.
    batch_size: int = 1
    #: Pixels of surrounding picture that the engine wants around the mask.
    context: int = 32

    @abstractmethod
    def inpaint(self, frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Return a copy of ``frame`` with the masked pixels filled in.

        ``frame`` is a BGR ``uint8`` array and must not be modified. ``mask`` is
        ``uint8`` with the same height and width, 255 where pixels are missing.
        """

    def inpaint_batch(self, frames: Sequence[np.ndarray], mask: np.ndarray) -> list[np.ndarray]:
        """Fill in consecutive frames that share one mask."""
        return [self.inpaint(frame, mask) for frame in frames]

    def close(self) -> None:  # noqa: B027 - optional hook
        """Release resources. Called once when processing ends."""
