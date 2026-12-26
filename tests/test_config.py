from __future__ import annotations

import json
from pathlib import Path

import pytest

from bodhi_unwatermark.cli import _settings
from bodhi_unwatermark.config import BBox, Config, load_config
from bodhi_unwatermark.utils import BodhiError

ROOT = Path(__file__).parent.parent


def test_bbox_in_pixels():
    assert BBox.parse("10, 20,30,40").to_pixels(100, 100) == (10, 20, 40, 60)


def test_bbox_in_percent():
    assert BBox.parse("50%,50%,25%,10%").to_pixels(200, 100) == (100, 50, 150, 60)


def test_bbox_is_clipped_to_the_frame():
    assert BBox.parse("90,90,50,50").to_pixels(100, 100) == (90, 90, 100, 100)


@pytest.mark.parametrize(
    "text", ["", "1,2,3", "1,2,3,x", "-1,0,5,5", "0,0,0,5", "1%,2,3,4", "nan,0,5,5", "0,0,inf,5"]
)
def test_bad_bbox_is_rejected(text):
    with pytest.raises(BodhiError, match="Invalid box"):
        BBox.parse(text)


def test_bbox_outside_the_frame_is_rejected():
    with pytest.raises(BodhiError, match="outside"):
        BBox.parse("200,0,10,10").to_pixels(100, 100)


@pytest.mark.parametrize(
    "value", ["1,2,3,4", [1, 2, 3, 4], ["1,2,3,4"], [[1, 2, 3, 4]], BBox(1, 2, 3, 4)]
)
def test_config_accepts_every_bbox_spelling(value):
    assert Config(bbox=value).bbox == (BBox(1, 2, 3, 4),)


@pytest.mark.parametrize(
    "settings",
    [
        {"dilate": -1},
        {"radius": "big"},
        {"crf": 99},
        {"detect_sensitivity": 2},
        {"detect_samples": 1.5},
        {"overwrite": "yes"},
        {"suffix": "../x"},
        {"method": None},
        {"bbox": 5},
    ],
)
def test_bad_values_are_rejected(settings):
    with pytest.raises(BodhiError):
        Config(**settings)


def test_yaml_and_json_give_the_same_config(tmp_path):
    settings = {"bbox": [[1, 2, 3, 4]], "method": "ns", "crf": 20}
    (tmp_path / "c.json").write_text(json.dumps(settings))
    (tmp_path / "c.yaml").write_text("bbox:\n  - [1, 2, 3, 4]\nmethod: ns\ncrf: 20\n")
    assert load_config(tmp_path / "c.json") == load_config(tmp_path / "c.yaml")


def test_paths_in_a_file_are_relative_to_it(tmp_path):
    (tmp_path / "c.yaml").write_text("mask: logo.png\n")
    assert load_config(tmp_path / "c.yaml").mask == tmp_path / "logo.png"


def test_empty_file_gives_defaults(tmp_path):
    (tmp_path / "c.yaml").write_text("")
    assert load_config(tmp_path / "c.yaml") == Config()


@pytest.mark.parametrize(
    ("name", "text", "message"),
    [
        ("c.yaml", "metod: telea", "Unknown setting"),
        ("c.yaml", "a: [", "not valid"),
        ("c.json", "{", "not valid"),
        ("c.yaml", "- 1", "key: value"),
        ("c.toml", "", "must be .yaml"),
    ],
)
def test_bad_files_are_explained(tmp_path, name, text, message):
    (tmp_path / name).write_text(text)
    with pytest.raises(BodhiError, match=message):
        load_config(tmp_path / name)


def test_missing_file():
    with pytest.raises(BodhiError, match="Cannot read"):
        load_config("nowhere.yaml")


def test_command_line_wins_over_the_file(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("mask: logo.png\nmethod: ns\ncrf: 20\n")
    config = _settings(path, ["1,2,3,4"], crf=10)
    assert (config.crf, config.method) == (10, "ns")
    assert config.bbox == (BBox(1, 2, 3, 4),)
    assert config.mask is None


def test_sample_config_lists_the_defaults():
    assert load_config(ROOT / "examples" / "sample_config.yaml") == Config()
