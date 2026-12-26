"""Configuration: defaults, YAML/JSON files and validation.

Values are resolved in this order, later ones winning:
built-in defaults, the config file, command-line flags.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

import yaml

from .utils import BodhiError


@dataclass(frozen=True)
class BBox:
    """A rectangle, in pixels or as percentages of the frame."""

    x: float
    y: float
    width: float
    height: float
    percent: bool = False

    @classmethod
    def parse(cls, value: Any) -> BBox:
        """Accept ``"x,y,w,h"``, ``"x%,y%,w%,h%"`` or a list of four numbers."""
        if isinstance(value, BBox):
            return value
        parts = value.split(",") if isinstance(value, str) else value
        if not isinstance(parts, (list, tuple)) or len(parts) != 4:
            raise BodhiError(f"Invalid box {value!r}: expected x,y,width,height")
        texts = [str(part).strip() for part in parts]
        with_percent = [text.endswith("%") for text in texts]
        if any(with_percent) and not all(with_percent):
            raise BodhiError(f"Invalid box {value!r}: use pixels or percentages, not both")
        try:
            x, y, width, height = (float(text.removesuffix("%")) for text in texts)
        except ValueError:
            raise BodhiError(f"Invalid box {value!r}: values must be numbers") from None
        # Written so that NaN fails too.
        if not (0 <= x < float("inf") and 0 <= y < float("inf")):
            raise BodhiError(f"Invalid box {value!r}: x and y must be 0 or more")
        if not (0 < width < float("inf") and 0 < height < float("inf")):
            raise BodhiError(f"Invalid box {value!r}: width and height must be positive")
        return cls(x, y, width, height, all(with_percent))

    def to_pixels(self, frame_width: int, frame_height: int) -> tuple[int, int, int, int]:
        """Return ``(x0, y0, x1, y1)`` clipped to the frame."""
        scale_x = frame_width / 100 if self.percent else 1
        scale_y = frame_height / 100 if self.percent else 1
        x0, y0 = round(self.x * scale_x), round(self.y * scale_y)
        x1 = min(frame_width, round((self.x + self.width) * scale_x))
        y1 = min(frame_height, round((self.y + self.height) * scale_y))
        if x0 >= x1 or y0 >= y1:
            raise BodhiError(
                f"Box {self} is outside the {frame_width}x{frame_height} frame or empty"
            )
        return x0, y0, x1, y1

    def __str__(self) -> str:
        unit = "%" if self.percent else ""
        return ",".join(f"{v:g}{unit}" for v in (self.x, self.y, self.width, self.height))


@dataclass(frozen=True)
class Config:
    """All settings for one run. With no ``bbox`` or ``mask``, detection is automatic."""

    # Where the watermark is
    bbox: tuple[BBox, ...] = field(default_factory=tuple)
    mask: Path | None = None
    dilate: int = 3

    # Automatic detection
    detect_samples: int = 60
    detect_sensitivity: float = 0.5
    detect_max_regions: int = 4

    # Inpainting
    method: str = "telea"
    radius: float = 4.0
    device: str = "auto"
    model_path: Path | None = None

    # Encoding
    crf: int | None = None
    preset: str = "medium"

    # Files
    suffix: str = "_clean"
    overwrite: bool = False
    recursive: bool = False

    def __post_init__(self) -> None:
        boxes = self.bbox
        if boxes is None:
            boxes = ()
        elif isinstance(boxes, (str, BBox)) or (
            isinstance(boxes, (list, tuple))
            and len(boxes) == 4
            and all(isinstance(v, (int, float)) for v in boxes)
        ):
            boxes = (boxes,)
        elif not isinstance(boxes, (list, tuple)):
            raise BodhiError("bbox must be a box or a list of boxes")
        object.__setattr__(self, "bbox", tuple(BBox.parse(box) for box in boxes))

        for name in ("mask", "model_path"):
            value = getattr(self, name)
            if value is not None:
                if not isinstance(value, (str, Path)):
                    raise BodhiError(f"{name} must be a path")
                object.__setattr__(self, name, Path(value).expanduser())

        self._check_number("dilate", 0, 200, integer=True)
        self._check_number("detect_samples", 5, 500, integer=True)
        self._check_number("detect_sensitivity", 0, 1)
        self._check_number("detect_max_regions", 1, 50, integer=True)
        self._check_number("radius", 0.5, 100)
        if self.crf is not None:
            self._check_number("crf", 0, 63, integer=True)
        for name in ("method", "device", "preset", "suffix"):
            if not isinstance(getattr(self, name), str):
                raise BodhiError(f"{name} must be text")
        if "/" in self.suffix or "\\" in self.suffix:
            raise BodhiError("suffix must not contain a path separator")
        for name in ("overwrite", "recursive"):
            if not isinstance(getattr(self, name), bool):
                raise BodhiError(f"{name} must be true or false")

    def _check_number(self, name: str, low: float, high: float, integer: bool = False) -> None:
        value = getattr(self, name)
        kinds = int if integer else (int, float)
        if isinstance(value, bool) or not isinstance(value, kinds) or not low <= value <= high:
            kind = "a whole number" if integer else "a number"
            raise BodhiError(f"{name} must be {kind} from {low} to {high}, got {value!r}")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Config:
        known = {item.name for item in fields(cls)}
        unknown = sorted(str(key) for key in data if key not in known)
        if unknown:
            raise BodhiError(
                f"Unknown setting(s): {', '.join(unknown)}. Valid settings: "
                + ", ".join(sorted(known))
            )
        return cls(**data)

    def merged(self, **overrides: Any) -> Config:
        """Return a copy with every override that is not ``None`` applied."""
        return replace(self, **{k: v for k, v in overrides.items() if v is not None})


def load_config(path: Path | str) -> Config:
    """Read a ``.yaml``, ``.yml`` or ``.json`` file.

    Relative paths inside the file are resolved against the file's own folder.
    """
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise BodhiError(f"Cannot read config file {path}: {error.strerror}") from error
    try:
        if path.suffix.lower() == ".json":
            data = json.loads(text)
        elif path.suffix.lower() in {".yaml", ".yml"}:
            data = yaml.safe_load(text)
        else:
            raise BodhiError(f"Config file must be .yaml, .yml or .json: {path}")
    except (json.JSONDecodeError, yaml.YAMLError) as error:
        raise BodhiError(f"Config file {path} is not valid: {error}") from error
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise BodhiError(f"Config file {path} must contain settings as key: value pairs")
    config = Config.from_dict(data)
    resolved = {
        name: path.parent / value
        for name in ("mask", "model_path")
        if (value := getattr(config, name)) is not None
    }
    return replace(config, **resolved)
