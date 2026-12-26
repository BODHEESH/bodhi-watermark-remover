"""Command-line interface."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated

import cv2
import typer

from . import __version__
from .config import BBox, Config, load_config
from .detector import detect_watermark
from .mask import draw_overlay
from .pipeline import build_mask, process_batch, process_video
from .utils import BodhiError, get_logger, setup_logging
from .video_io import probe, read_frames

app = typer.Typer(
    name="bodhi-unwatermark",
    help="Free and open-source AI video watermark remover by BODHI.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)

ConfigOption = Annotated[
    Path | None, typer.Option("--config", "-c", help="YAML or JSON file with settings.")
]
BBoxOption = Annotated[
    list[str] | None,
    typer.Option(
        "--bbox",
        "-b",
        help="Watermark box as x,y,width,height in pixels, or 80%,90%,18%,8%. Repeatable.",
    ),
]
MaskOption = Annotated[
    Path | None, typer.Option("--mask", "-m", help="Mask image. White marks the watermark.")
]
DilateOption = Annotated[
    int | None, typer.Option(help="Grow a detected or loaded mask by this many pixels.")
]
SensitivityOption = Annotated[
    float | None, typer.Option(help="Automatic detection: 0 (strict) to 1 (finds faint marks).")
]
SamplesOption = Annotated[
    int | None, typer.Option(help="Automatic detection: number of frames to analyse.")
]
MethodOption = Annotated[
    str | None, typer.Option("--method", help="telea, ns, lama, or an installed plug-in.")
]
RadiusOption = Annotated[float | None, typer.Option(help="Inpainting radius for telea and ns.")]
DeviceOption = Annotated[str | None, typer.Option(help="Device for lama: auto, cpu, cuda or mps.")]
CrfOption = Annotated[
    int | None, typer.Option(help="Quality, lower is better. Default: 16, or 24 for WebM.")
]
PresetOption = Annotated[str | None, typer.Option(help="x264 preset, such as fast or slow.")]
OverwriteOption = Annotated[
    bool | None, typer.Option("--overwrite", help="Replace existing output files.")
]
VerboseOption = Annotated[bool, typer.Option("--verbose", "-v", help="Show more detail.")]
QuietOption = Annotated[bool, typer.Option("--quiet", "-q", help="Show only problems.")]


def _settings(config_path: Path | None, bbox: list[str] | None, **overrides: object) -> Config:
    config = load_config(config_path) if config_path else Config()
    boxes = tuple(BBox.parse(text) for text in bbox) if bbox else None
    # A location given on the command line replaces the one from the file.
    if boxes and overrides.get("mask") is None:
        config = Config(**{**vars(config), "mask": None})
    if overrides.get("mask") is not None and not boxes:
        config = config.merged(bbox=())
    return config.merged(bbox=boxes, **overrides)


def _show_version(value: bool) -> None:
    if value:
        typer.echo(f"bodhi-unwatermark {__version__}")
        raise typer.Exit


@app.callback()
def _root(
    version: Annotated[
        bool,
        typer.Option(
            "--version", callback=_show_version, is_eager=True, help="Show the version and exit."
        ),
    ] = False,
) -> None:
    pass


@app.command()
def remove(
    source: Annotated[Path, typer.Argument(metavar="INPUT", help="Video file to clean.")],
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Default: INPUT with _clean added.")
    ] = None,
    config: ConfigOption = None,
    bbox: BBoxOption = None,
    mask: MaskOption = None,
    dilate: DilateOption = None,
    sensitivity: SensitivityOption = None,
    samples: SamplesOption = None,
    method: MethodOption = None,
    radius: RadiusOption = None,
    device: DeviceOption = None,
    crf: CrfOption = None,
    preset: PresetOption = None,
    overwrite: OverwriteOption = None,
    verbose: VerboseOption = False,
    quiet: QuietOption = False,
) -> None:
    """Remove the watermark from one video.

    Without --bbox or --mask, the watermark is detected automatically.
    """
    setup_logging(verbose, quiet)
    settings = _settings(
        config,
        bbox,
        mask=mask,
        dilate=dilate,
        detect_sensitivity=sensitivity,
        detect_samples=samples,
        method=method,
        radius=radius,
        device=device,
        crf=crf,
        preset=preset,
        overwrite=overwrite,
    )
    progress = (lambda done, total: None) if quiet else None
    typer.echo(process_video(source, output, settings, progress))


@app.command()
def batch(
    folder: Annotated[Path, typer.Argument(metavar="FOLDER", help="Folder with videos.")],
    output: Annotated[Path, typer.Option("--output", "-o", help="Folder for the results.")],
    config: ConfigOption = None,
    bbox: BBoxOption = None,
    mask: MaskOption = None,
    dilate: DilateOption = None,
    sensitivity: SensitivityOption = None,
    samples: SamplesOption = None,
    method: MethodOption = None,
    radius: RadiusOption = None,
    device: DeviceOption = None,
    crf: CrfOption = None,
    preset: PresetOption = None,
    recursive: Annotated[
        bool | None, typer.Option("--recursive", "-r", help="Include subfolders.")
    ] = None,
    overwrite: OverwriteOption = None,
    verbose: VerboseOption = False,
    quiet: QuietOption = False,
) -> None:
    """Remove watermarks from every video in a folder.

    Existing outputs are skipped, so an interrupted batch can be resumed.
    """
    setup_logging(verbose, quiet)
    settings = _settings(
        config,
        bbox,
        mask=mask,
        dilate=dilate,
        detect_sensitivity=sensitivity,
        detect_samples=samples,
        method=method,
        radius=radius,
        device=device,
        crf=crf,
        preset=preset,
        recursive=recursive,
        overwrite=overwrite,
    )
    result = process_batch(folder, output, settings)
    typer.echo(
        f"{len(result.done)} done, {len(result.skipped)} skipped, {len(result.failed)} failed"
    )
    if result.failed:
        raise typer.Exit(1)


@app.command()
def detect(
    source: Annotated[Path, typer.Argument(metavar="INPUT", help="Video file to analyse.")],
    config: ConfigOption = None,
    sensitivity: SensitivityOption = None,
    samples: SamplesOption = None,
    save_mask: Annotated[
        Path | None, typer.Option(help="Save the mask as an image, for editing and --mask.")
    ] = None,
    verbose: VerboseOption = False,
) -> None:
    """Print the detected watermark regions as JSON."""
    setup_logging(verbose, quiet=not verbose)
    settings = _settings(config, None, detect_sensitivity=sensitivity, detect_samples=samples)
    found = detect_watermark(
        probe(source),
        settings.detect_samples,
        settings.detect_sensitivity,
        settings.detect_max_regions,
    )
    if save_mask:
        _save_image(save_mask, found.mask)
    regions = [
        {"bbox": [x0, y0, x1 - x0, y1 - y0], "confidence": region.confidence}
        for region in found.regions
        for x0, y0, x1, y1 in [region.box]
    ]
    typer.echo(json.dumps(regions, indent=2))


@app.command()
def preview(
    source: Annotated[Path, typer.Argument(metavar="INPUT", help="Video file to look at.")],
    output: Annotated[Path, typer.Option("--output", "-o", help="Image to write (.png or .jpg).")],
    time: Annotated[float, typer.Option(help="Position in seconds.", min=0)] = 0.0,
    config: ConfigOption = None,
    bbox: BBoxOption = None,
    mask: MaskOption = None,
    dilate: DilateOption = None,
    sensitivity: SensitivityOption = None,
    samples: SamplesOption = None,
    verbose: VerboseOption = False,
) -> None:
    """Save one frame with the area to be removed tinted red.

    Use it to check a box or the automatic detection before a long run.
    """
    setup_logging(verbose)
    settings = _settings(
        config,
        bbox,
        mask=mask,
        dilate=dilate,
        detect_sensitivity=sensitivity,
        detect_samples=samples,
    )
    info = probe(source)
    if info.duration and time >= info.duration:
        raise BodhiError(f"--time must be less than the duration, {info.duration:.2f} seconds")
    area = build_mask(info, settings)
    frames = read_frames(info, start=time)
    frame = next(frames)
    frames.close()  # type: ignore[attr-defined]
    _save_image(output, draw_overlay(frame, area))
    typer.echo(output)


def _save_image(path: Path, image) -> None:
    try:
        ok, data = cv2.imencode(path.suffix or ".png", image)
    except cv2.error:
        ok = False
    if not ok:
        raise BodhiError(f"Unsupported image type: {path}. Use .png or .jpg")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data.tobytes())
    except OSError as error:
        raise BodhiError(f"Cannot write {path}: {error.strerror}") from error


def main() -> None:
    """Entry point that turns expected failures into a short message."""
    try:
        app()
    except BodhiError as error:
        if get_logger().handlers:
            get_logger().error("%s", error)
        else:
            typer.echo(f"Error: {error}", err=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
