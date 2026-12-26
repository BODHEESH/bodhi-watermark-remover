from __future__ import annotations

import numpy as np
import pytest
from conftest import WATERMARK_BOX, add_watermark, scene
from PIL import Image

from bodhi_unwatermark.config import BBox
from bodhi_unwatermark.detector import detect_in_frames
from bodhi_unwatermark.mask import (
    check_mask,
    dilate_mask,
    draw_overlay,
    load_mask,
    mask_from_boxes,
    work_areas,
)
from bodhi_unwatermark.utils import BodhiError


def test_mask_from_boxes():
    mask = mask_from_boxes([BBox(1, 2, 3, 4), BBox(50, 50, 10, 10, percent=True)], 20, 10)
    assert mask.shape == (10, 20)
    assert mask.dtype == np.uint8
    assert (mask[2:6, 1:4] == 255).all()
    assert (mask > 0).sum() == 12 + 2


def test_load_mask_thresholds_and_resizes(tmp_path):
    pixels = np.zeros((10, 20), np.uint8)
    pixels[:5] = 200
    pixels[5:] = 100
    Image.fromarray(pixels).save(tmp_path / "m.png")
    mask = load_mask(tmp_path / "m.png", 40, 20)
    assert mask.shape == (20, 40)
    assert (mask[:10] == 255).all()
    assert not mask[10:].any()


def test_load_mask_rejects_another_shape(tmp_path):
    Image.new("L", (10, 10)).save(tmp_path / "m.png")
    with pytest.raises(BodhiError, match="does not match"):
        load_mask(tmp_path / "m.png", 40, 20)


def test_load_mask_rejects_other_files(tmp_path):
    (tmp_path / "m.png").write_text("not an image")
    with pytest.raises(BodhiError, match="Cannot read mask"):
        load_mask(tmp_path / "m.png", 40, 20)


def test_dilate_grows_the_mask():
    mask = np.zeros((21, 21), np.uint8)
    mask[10, 10] = 255
    assert dilate_mask(mask, 0) is mask
    grown = dilate_mask(mask, 2)
    assert grown[10, 8] == grown[12, 10] == 255
    assert grown[10, 7] == 0


@pytest.mark.parametrize(("value", "message"), [(0, "empty"), (255, "whole frame")])
def test_useless_masks_are_rejected(value, message):
    with pytest.raises(BodhiError, match=message):
        check_mask(np.full((5, 5), value, np.uint8))


def test_work_areas_cover_the_mask_without_overlap():
    mask = np.zeros((100, 200), np.uint8)
    mask[10:20, 10:20] = 255
    mask[10:20, 30:40] = 255  # close enough to share an area with the first
    mask[80:90, 180:200] = 255
    areas = work_areas(mask, 8)
    assert areas == [(2, 2, 48, 28), (172, 72, 200, 98)]


def test_overlay_only_touches_the_mask():
    frame = np.full((20, 20, 3), 100, np.uint8)
    mask = np.zeros((20, 20), np.uint8)
    mask[5:10, 5:10] = 255
    result = draw_overlay(frame, mask)
    assert (result[mask == 0] == 100).all()
    assert (result[mask > 0] != 100).any()
    assert (frame == 100).all()


@pytest.mark.parametrize("opacity", [0.35, 0.6, 1.0])
def test_detector_finds_the_watermark(opacity):
    found = detect_in_frames(add_watermark(scene(), opacity))
    assert len(found.regions) == 1
    x0, y0, x1, y1 = found.regions[0].box
    x, y, w, h = WATERMARK_BOX
    assert x - 6 <= x0 <= x + 10 and y - 6 <= y0 <= y + 10
    assert x + w - 10 <= x1 <= x + w + 6 and y + h - 10 <= y1 <= y + h + 6
    outside = found.mask.copy()
    outside[y - 6 : y + h + 6, x - 6 : x + w + 6] = 0
    assert not outside.any()


def test_detector_mask_covers_the_letters(clean_frames, marked_frames):
    mask = dilate_mask(detect_in_frames(marked_frames).mask, 3)
    changed = np.abs(marked_frames[0].astype(int) - clean_frames[0]).max(axis=2) > 25
    assert (mask[changed] > 0).mean() > 0.98


def test_detector_ignores_clean_video():
    with pytest.raises(BodhiError, match="No watermark was detected"):
        detect_in_frames(scene())


def test_detector_does_not_guess_on_a_locked_off_shot():
    still = add_watermark(scene(1)) * 30
    with pytest.raises(BodhiError, match="No watermark was detected"):
        detect_in_frames(still)


def test_detector_needs_several_frames():
    with pytest.raises(BodhiError, match="too short"):
        detect_in_frames(scene(2))
