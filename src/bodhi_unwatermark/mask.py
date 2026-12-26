"""Watermark masks: 8-bit images where 255 marks pixels to rebuild."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from .config import BBox
from .utils import BodhiError, get_logger

Box = tuple[int, int, int, int]
"""Pixel rectangle ``(x0, y0, x1, y1)``, with the end coordinates excluded."""


def mask_from_boxes(boxes: Iterable[BBox], width: int, height: int) -> np.ndarray:
    mask = np.zeros((height, width), np.uint8)
    for box in boxes:
        x0, y0, x1, y1 = box.to_pixels(width, height)
        mask[y0:y1, x0:x1] = 255
    return mask


def load_mask(path: Path, width: int, height: int) -> np.ndarray:
    """Load a black-and-white mask image. White marks the watermark."""
    try:
        with Image.open(path) as image:
            image = image.convert("L")
            if image.size != (width, height):
                if abs(image.width / image.height - width / height) > 0.01:
                    raise BodhiError(
                        f"Mask {path} is {image.width}x{image.height}, "
                        f"which does not match the {width}x{height} video"
                    )
                get_logger().warning("Resizing mask %s to %dx%d", path, width, height)
                image = image.resize((width, height), Image.Resampling.NEAREST)
            pixels = np.asarray(image)
    except (OSError, UnidentifiedImageError) as error:
        raise BodhiError(f"Cannot read mask image {path}: {error}") from error
    return np.where(pixels > 127, 255, 0).astype(np.uint8)


def dilate_mask(mask: np.ndarray, pixels: int) -> np.ndarray:
    """Grow the mask to cover soft edges and compression halos."""
    if pixels <= 0:
        return mask
    size = 2 * pixels + 1
    return cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))


def check_mask(mask: np.ndarray) -> None:
    """Reject masks that leave nothing to do or nothing to rebuild from."""
    if not mask.any():
        raise BodhiError("The watermark mask is empty")
    if mask.all():
        raise BodhiError("The watermark mask covers the whole frame")


def work_areas(mask: np.ndarray, context: int) -> list[Box]:
    """Return rectangles that hold the mask plus ``context`` pixels around it.

    Only these areas are inpainted, which is much faster than whole frames.
    Rectangles that overlap are merged, so no masked pixel is handled twice.
    """
    height, width = mask.shape
    count, _, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8))
    boxes: list[Box] = []
    for x, y, w, h, _ in stats[1:count].tolist():
        box = (
            max(0, x - context),
            max(0, y - context),
            min(width, x + w + context),
            min(height, y + h + context),
        )
        # A merged box can reach boxes that were apart before, so repeat.
        while hits := [other for other in boxes if _overlap(box, other)]:
            boxes = [other for other in boxes if other not in hits]
            group = [box, *hits]
            box = (
                min(b[0] for b in group),
                min(b[1] for b in group),
                max(b[2] for b in group),
                max(b[3] for b in group),
            )
        boxes.append(box)
    return sorted(boxes)


def _overlap(a: Box, b: Box) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def draw_overlay(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Tint the masked pixels red, for previews."""
    result = frame.copy()
    selected = mask > 0
    result[selected] = (result[selected] * 0.4 + np.array([0, 0, 255]) * 0.6).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(result, contours, -1, (0, 255, 255), 1)
    return result
