"""Best-effort detection of overlays that stay in one place.

The idea: when the picture moves, the edges of the scene change from frame to
frame, but the edges of an overlay do not. The per-pixel median of the image
gradient over time therefore cancels the scene and keeps the overlay, even when
the overlay is semi-transparent. See "On the Effectiveness of Visible Watermarks"
(Dekel et al., CVPR 2017) for the background of this approach.

A locked-off shot has no such difference, so the detector reports nothing there
instead of guessing.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import cv2
import numpy as np

from .mask import Box
from .utils import BodhiError, get_logger
from .video_io import VideoInfo, read_frames

_WORK_SIZE = 960  # longest side used for the analysis
_MIN_FRAMES = 5


@dataclass(frozen=True)
class Region:
    """One detected overlay. ``confidence`` ranges from 0 to 1."""

    box: Box
    confidence: float


@dataclass(frozen=True)
class Detection:
    mask: np.ndarray
    regions: tuple[Region, ...]


def detect_watermark(
    info: VideoInfo, samples: int = 60, sensitivity: float = 0.5, max_regions: int = 4
) -> Detection:
    """Find static overlays in a video, or raise :class:`BodhiError`."""
    detection = detect_in_frames(read_frames(info, samples), sensitivity, max_regions)
    for region in detection.regions:
        x0, y0, x1, y1 = region.box
        get_logger().info(
            "Detected overlay at %d,%d,%d,%d (confidence %.0f%%)",
            *(x0, y0, x1 - x0, y1 - y0),
            region.confidence * 100,
        )
    return detection


def detect_in_frames(
    frames: Iterable[np.ndarray], sensitivity: float = 0.5, max_regions: int = 4
) -> Detection:
    """Find static overlays in a sequence of BGR frames."""
    grays = []
    shape = (0, 0)
    for frame in frames:
        shape = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        scale = _WORK_SIZE / max(shape)
        if scale < 1:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        grays.append(gray)
    if len(grays) < _MIN_FRAMES:
        raise _not_found("the video is too short")

    stack = np.stack(grays)
    edges, motion = _static_edges(stack, sensitivity)
    height, width = edges.shape
    if _is_locked_off(edges):
        raise _not_found("the camera does not move, so an overlay looks like the scenery")

    # Join the letters of a text and the strokes of a logo into one region.
    reach = max(5, round(min(height, width) * 0.03))
    joined = cv2.morphologyEx(
        edges, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (2 * reach + 1, reach))
    )
    count, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
    candidates = []
    for index in range(1, count):
        x, y, w, h = (int(v) for v in stats[index][:4])
        strokes = (labels[y : y + h, x : x + w] == index) & (edges[y : y + h, x : x + w] > 0)
        score = _score((x, y, w, h), int(strokes.sum()), motion)
        if score > 0:
            candidates.append((score, index, (x, y, w, h)))
    if not candidates:
        raise _not_found("no overlay stands out from the moving picture")

    candidates.sort(reverse=True)
    minimum = max(0.15, candidates[0][0] * 0.5)
    chosen = [c for c in candidates if c[0] >= minimum][:max_regions]
    if not chosen:
        raise _not_found("the picture barely moves around the possible overlays")

    small = np.zeros((height, width), np.uint8)
    for _, index, _ in chosen:
        small |= _fill(np.where(labels == index, edges, 0).astype(np.uint8))
    mask = cv2.resize(small, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    mask = np.where(mask > 60, 255, 0).astype(np.uint8)

    factor_x, factor_y = shape[1] / width, shape[0] / height
    regions = tuple(
        Region(
            (
                int(x * factor_x),
                int(y * factor_y),
                min(shape[1], int(np.ceil((x + w) * factor_x))),
                min(shape[0], int(np.ceil((y + h) * factor_y))),
            ),
            round(score, 2),
        )
        for score, _, (x, y, w, h) in chosen
    )
    return Detection(mask, regions)


def _static_edges(stack: np.ndarray, sensitivity: float) -> tuple[np.ndarray, np.ndarray]:
    """Return a mask of edges that persist over time, and a map of local motion."""
    _count, height, width = stack.shape
    threshold = 14.0 - 8.0 * sensitivity
    magnitude = np.empty((height, width), np.float32)
    coherence = np.empty((height, width), np.float32)
    deviation = np.empty((height, width), np.float32)

    # Work in horizontal strips: 500 full gradient images would not fit in memory.
    strip = 64
    for top in range(0, height, strip):
        bottom = min(height, top + strip)
        y0, y1 = max(0, top - 1), min(height, bottom + 1)
        inner = slice(top - y0, top - y0 + bottom - top)
        part = stack[:, y0:y1]
        gx = np.stack([cv2.Sobel(f, cv2.CV_32F, 1, 0, scale=0.25)[inner] for f in part])
        gy = np.stack([cv2.Sobel(f, cv2.CV_32F, 0, 1, scale=0.25)[inner] for f in part])
        median = np.hypot(np.median(gx, axis=0), np.median(gy, axis=0))
        typical = np.hypot(gx, gy).mean(axis=0)
        magnitude[top:bottom] = median
        # Close to 1 when the gradient has the same strength and direction in all frames.
        coherence[top:bottom] = np.hypot(gx.mean(axis=0), gy.mean(axis=0)) / (typical + 1e-3)
        deviation[top:bottom] = stack[:, top:bottom].std(axis=0)

    edges = np.where((magnitude > threshold) & (coherence > 0.6), 255, 0).astype(np.uint8)
    # Black bars and the frame border are static too. Skip the outermost pixels.
    edges[:2], edges[-2:], edges[:, :2], edges[:, -2:] = 0, 0, 0, 0
    return edges, deviation


def _is_locked_off(edges: np.ndarray) -> bool:
    """Tell a static scene, with lasting edges all over, from a few overlays."""
    share = cv2.resize((edges > 0).astype(np.float32), (12, 12), interpolation=cv2.INTER_AREA)
    return float((share > 0.002).mean()) > 0.35


def _score(box: tuple[int, int, int, int], strokes: int, motion: np.ndarray) -> float:
    """Rate how much a region looks like an overlay, from 0 to 1."""
    height, width = motion.shape
    x, y, w, h = box
    if strokes < 20 or w < 6 or h < 6:
        return 0.0
    if w > width * 0.7 or h > height * 0.7 or w * h > width * height * 0.2:
        return 0.0  # letterbox edges, or a static scene

    # The picture around an overlay has to move, or the region may be scenery.
    margin = max(8, min(height, width) // 25)
    y0, y1 = max(0, y - margin), min(height, y + h + margin)
    x0, x1 = max(0, x - margin), min(width, x + w + margin)
    around = motion[y0:y1, x0:x1].copy()
    around[y - y0 : y - y0 + h, x - x0 : x - x0 + w] = np.nan
    values = around[~np.isnan(around)]
    moving = float(np.median(values)) if values.size else 0.0
    motion_score = min(1.0, max(0.0, moving - 3.0) / 12.0)

    size_score = min(1.0, strokes / 150)
    # Watermarks usually sit near an edge or a corner of the frame.
    centre_x, centre_y = (x + w / 2) / width, (y + h / 2) / height
    distance = min(centre_x, 1 - centre_x, centre_y, 1 - centre_y)
    place_score = 1.0 - 2.0 * max(0.0, distance - 0.2)
    return motion_score * size_score * place_score


def _fill(edges: np.ndarray) -> np.ndarray:
    """Turn stroke outlines into solid shapes."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    solid = np.zeros_like(edges)
    cv2.drawContours(solid, contours, -1, 255, cv2.FILLED)
    return solid


def _not_found(reason: str) -> BodhiError:
    return BodhiError(
        f"No watermark was detected: {reason}. "
        "Mark it yourself with --bbox x,y,width,height or --mask image.png"
    )
