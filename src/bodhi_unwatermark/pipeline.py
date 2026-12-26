"""Orchestration: probe, build the mask, inpaint every frame, write the result."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path

import numpy as np

from .config import Config
from .detector import detect_watermark
from .inpainters import Inpainter, create_inpainter
from .mask import Box, check_mask, dilate_mask, load_mask, mask_from_boxes, work_areas
from .utils import (
    VIDEO_EXTENSIONS,
    BodhiError,
    ProgressCallback,
    ProgressLogger,
    default_output_path,
    find_videos,
    get_logger,
    is_video,
)
from .video_io import VideoInfo, VideoWriter, probe, read_frames


@dataclass
class BatchResult:
    """What happened to each file of a batch."""

    done: list[Path] = field(default_factory=list)
    skipped: list[Path] = field(default_factory=list)
    failed: dict[Path, str] = field(default_factory=dict)


def build_mask(info: VideoInfo, config: Config) -> np.ndarray:
    """Combine the boxes and the mask image, or detect the watermark."""
    if config.bbox or config.mask:
        mask = mask_from_boxes(config.bbox, info.width, info.height)
        if config.mask:
            mask |= dilate_mask(load_mask(config.mask, info.width, info.height), config.dilate)
    else:
        get_logger().info("Looking for a watermark in %s", info.path.name)
        detection = detect_watermark(
            info, config.detect_samples, config.detect_sensitivity, config.detect_max_regions
        )
        mask = dilate_mask(detection.mask, config.dilate)
    check_mask(mask)
    return mask


def process_video(
    source: Path | str,
    output: Path | str | None = None,
    config: Config | None = None,
    progress: ProgressCallback | None = None,
    inpainter: Inpainter | None = None,
) -> Path:
    """Remove the watermark from one video and return the path of the result.

    Pass ``inpainter`` to reuse a loaded model for several videos. The caller
    then has to close it.
    """
    config = config or Config()
    source = Path(source)
    output = Path(output) if output else default_output_path(source, config.suffix)
    _check_paths(source, output, config.overwrite)

    info = probe(source)
    get_logger().info(
        "%s: %dx%d, %.3f fps, about %d frames, audio: %s",
        *(source.name, info.width, info.height, float(info.fps), info.frame_count),
        ", ".join(info.audio_codecs) or "none",
    )
    if "10" in info.pix_fmt or "12" in info.pix_fmt or info.color_transfer == "smpte2084":
        get_logger().warning("High bit depth video is processed and saved with 8 bits per colour")
    mask = build_mask(info, config)

    engine = inpainter or create_inpainter(config)
    reporter = None if progress else ProgressLogger(source.name)
    report = progress or reporter
    assert report is not None
    try:
        areas = work_areas(mask, engine.context)
        done = 0
        with VideoWriter(info, output, config.crf, config.preset) as writer:
            frames = read_frames(info)
            try:
                while batch := list(islice(frames, max(1, engine.batch_size))):
                    for frame in clean_frames(batch, mask, areas, engine):
                        writer.write(frame)
                        done += 1
                        report(done, max(info.frame_count, done))
            finally:
                frames.close()  # type: ignore[attr-defined]
        if done < info.frame_count:  # the container's duration was only an estimate
            report(done, done)
    finally:
        if reporter:
            reporter.close()
        if inpainter is None:
            engine.close()
    get_logger().info("Saved %s (%d frames)", output, done)
    return output


def clean_frames(
    frames: Sequence[np.ndarray], mask: np.ndarray, areas: Sequence[Box], engine: Inpainter
) -> Iterator[np.ndarray]:
    """Inpaint consecutive frames. Pixels outside the mask are never changed."""
    results = [frame.copy() for frame in frames]
    for x0, y0, x1, y1 in areas:
        window = (slice(y0, y1), slice(x0, x1))
        hole = np.ascontiguousarray(mask[window])
        selected = hole > 0
        filled = engine.inpaint_batch([np.ascontiguousarray(f[window]) for f in frames], hole)
        if len(filled) != len(frames):
            raise BodhiError("The inpainting engine returned the wrong number of frames")
        for result, patch in zip(results, filled, strict=True):
            result[window][selected] = patch[selected]
    yield from results


def process_batch(folder: Path | str, output_folder: Path | str, config: Config) -> BatchResult:
    """Process every video in a folder. A file that fails does not stop the rest."""
    folder, output_folder = Path(folder), Path(output_folder)
    if folder.resolve() == output_folder.resolve():
        raise BodhiError("The output folder must be different from the input folder")
    videos = [
        path
        for path in find_videos(folder, config.recursive)
        if not path.resolve().is_relative_to(output_folder.resolve())
    ]
    if not videos:
        raise BodhiError(f"No videos in {folder}. Supported: {', '.join(sorted(VIDEO_EXTENSIONS))}")

    result = BatchResult()
    engine = create_inpainter(config)
    try:
        for number, path in enumerate(videos, 1):
            output = output_folder / path.relative_to(folder)
            get_logger().info("[%d/%d] %s", number, len(videos), path)
            if output.exists() and not config.overwrite:
                get_logger().info("Skipped, the output already exists: %s", output)
                result.skipped.append(path)
                continue
            try:
                process_video(path, output, config, inpainter=engine)
                result.done.append(path)
            except BodhiError as error:
                get_logger().error("%s: %s", path, error)
                result.failed[path] = str(error)
    finally:
        engine.close()
    return result


def _check_paths(source: Path, output: Path, overwrite: bool) -> None:
    if not source.is_file():
        raise BodhiError(f"Input file not found: {source}")
    for path in (source, output):
        if not is_video(path):
            raise BodhiError(
                f"Unsupported file type: {path}. Supported: {', '.join(sorted(VIDEO_EXTENSIONS))}"
            )
    if output.exists():
        if output.samefile(source):
            raise BodhiError("The output must not replace the input file")
        if not overwrite:
            raise BodhiError(f"{output} already exists. Use --overwrite to replace it")
