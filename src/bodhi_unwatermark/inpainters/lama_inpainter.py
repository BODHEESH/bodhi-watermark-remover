"""LaMa inpainting (https://github.com/advimman/lama), an optional AI engine.

PyTorch is imported only when this engine is used. The model (about 200 MB) is
downloaded once and checked against a known SHA-256 before it is loaded.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.request
import warnings
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ..utils import BodhiError, get_logger
from .base import Inpainter

MODEL_URL = "https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt"
MODEL_SHA256 = "344c77bbcb158f17dd143070d1e789f38a66c04202311ae3a258ef66667a9ea9"
_STRIDE = 8  # LaMa needs dimensions that are multiples of 8


def _cache_path() -> Path:
    root = os.environ.get("BODHI_CACHE_DIR")
    folder = Path(root) if root else Path.home() / ".cache" / "bodhi-unwatermark"
    return folder / "big-lama.pt"


def fetch_model(url: str = MODEL_URL, sha256: str = MODEL_SHA256) -> Path:
    """Return the local model file, downloading it on first use."""
    target = _cache_path()
    if target.is_file():
        return target
    get_logger().info("Downloading the LaMa model (about 200 MB) to %s", target)
    target.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    handle, name = tempfile.mkstemp(dir=target.parent, suffix=".download")
    temporary = Path(name)
    try:
        with os.fdopen(handle, "wb") as file, urllib.request.urlopen(url, timeout=60) as response:
            while chunk := response.read(1 << 20):
                digest.update(chunk)
                file.write(chunk)
        if digest.hexdigest() != sha256:
            raise BodhiError("The downloaded LaMa model is damaged (checksum mismatch). Try again.")
        temporary.replace(target)
    except OSError as error:
        raise BodhiError(f"Could not download the LaMa model: {error}") from error
    finally:
        temporary.unlink(missing_ok=True)
    return target


class LamaInpainter(Inpainter):
    context = 128

    def __init__(self, device: str = "auto", model_path: Path | None = None) -> None:
        try:
            import torch
        except ImportError as error:
            raise BodhiError(
                "The lama method needs PyTorch. Install it with: "
                'pip install "bodhi-unwatermark[ai]"'
            ) from error
        if not hasattr(torch.jit, "load"):
            # The published LaMa weights are a TorchScript file, which PyTorch 2.16 dropped.
            raise BodhiError(
                f"The lama method needs PyTorch older than 2.16, but {torch.__version__} is "
                'installed. Install a supported version with: pip install "torch>=2.1,<2.16"'
            )
        self._torch = torch
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if model_path is not None and not model_path.is_file():
            raise BodhiError(f"Model file not found: {model_path}")
        path = model_path or fetch_model()
        try:
            self._device = torch.device(device)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # TorchScript deprecation, handled above
                self._model = torch.jit.load(str(path), map_location=self._device).eval()
        except (RuntimeError, ValueError) as error:
            raise BodhiError(f"Could not load the LaMa model on {device}: {error}") from error
        self.batch_size = 4 if self._device.type == "cuda" else 1
        get_logger().info("LaMa is running on %s", device)

    def inpaint(self, frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
        return self.inpaint_batch([frame], mask)[0]

    def inpaint_batch(self, frames: Sequence[np.ndarray], mask: np.ndarray) -> list[np.ndarray]:
        torch = self._torch
        height, width = mask.shape
        pad = ((0, -height % _STRIDE), (0, -width % _STRIDE))
        images = np.stack([np.pad(f[:, :, ::-1], (*pad, (0, 0)), mode="symmetric") for f in frames])
        holes = np.pad((mask > 0).astype(np.float32), pad, mode="symmetric")

        image_tensor = torch.from_numpy(images).to(self._device).permute(0, 3, 1, 2).float() / 255
        mask_tensor = torch.from_numpy(holes).to(self._device)[None, None]
        mask_tensor = mask_tensor.expand(len(frames), -1, -1, -1)
        with torch.inference_mode():
            output = self._model(image_tensor, mask_tensor)
        output = (output.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()

        selected = mask > 0
        results = []
        for frame, filled in zip(frames, output, strict=True):
            result = frame.copy()
            result[selected] = filled[:height, :width, ::-1][selected]
            results.append(result)
        return results
