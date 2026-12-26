"""Reading and writing video through the ffmpeg command-line tools.

Frames travel over pipes as raw BGR, so nothing is written to disk in between
and any codec that the installed ffmpeg understands is accepted.
"""

from __future__ import annotations

import contextlib
import json
import shutil
import subprocess
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

from .utils import BodhiError, get_logger

# ffprobe's name for a YUV matrix, and the name the scale filter uses for it.
_MATRICES = {
    "bt709": "bt709",
    "smpte170m": "bt601",
    "bt470bg": "bt601",
    "bt2020nc": "bt2020",
    "fcc": "fcc",
    "smpte240m": "smpte240m",
}

# Audio codecs that can be copied into each container without re-encoding.
_AUDIO_COPY = {
    ".mp4": {"aac", "mp3", "ac3", "eac3", "alac", "opus", "flac"},
    ".mov": {"aac", "mp3", "ac3", "eac3", "alac", "pcm_s16le", "pcm_s24le", "pcm_s16be"},
    ".avi": {"mp3", "ac3", "pcm_s16le"},
    ".webm": {"opus", "vorbis"},
}
_AUDIO_FALLBACK = {".avi": "libmp3lame", ".webm": "libopus"}


@dataclass(frozen=True)
class VideoInfo:
    """What we need to know about the first video stream of a file."""

    path: Path
    width: int
    height: int
    fps: Fraction
    frame_count: int
    duration: float
    audio_codecs: tuple[str, ...] = ()
    pix_fmt: str = "yuv420p"
    color_space: str | None = None
    color_primaries: str | None = None
    color_transfer: str | None = None
    sample_aspect_ratio: str = "1:1"
    video_delay: float = 0.0

    @property
    def matrix(self) -> str:
        # Untagged video is decoded as BT.601 by ffmpeg. Using the same matrix
        # in both directions keeps the colours unchanged.
        return _MATRICES.get(self.color_space or "", "bt601")


def _require(tool: str) -> str:
    found = shutil.which(tool)
    if not found:
        raise BodhiError(f"{tool} was not found. Install FFmpeg: https://ffmpeg.org/download.html")
    return found


def _source(path: Path) -> str:
    # The prefix stops ffmpeg from reading a name such as "a:b.mp4" as a protocol.
    return f"file:{path}"


def _fraction(text: str | None) -> Fraction:
    try:
        return Fraction(text or "0")
    except (ValueError, ZeroDivisionError):
        return Fraction(0)


def _number(text: object) -> float:
    try:
        return float(text)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0


def probe(path: Path | str) -> VideoInfo:
    """Inspect a video file with ffprobe."""
    path = Path(path)
    if not path.is_file():
        raise BodhiError(f"Input file not found: {path}")
    command = [_require("ffprobe"), "-v", "error", "-show_streams", "-show_format"]
    command += ["-of", "json", _source(path)]
    result = subprocess.run(command, capture_output=True, text=True, errors="replace")
    if result.returncode != 0:
        raise BodhiError(f"Cannot read {path}: {_last_line(result.stderr)}")
    data = json.loads(result.stdout)
    streams = data.get("streams", [])
    videos = [
        s
        for s in streams
        if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")
    ]
    if not videos:
        raise BodhiError(f"No video stream in {path}")
    video = videos[0]

    width, height = int(video["width"]), int(video["height"])
    rotation = _number(video.get("tags", {}).get("rotate"))
    for side_data in video.get("side_data_list", []):
        rotation = _number(side_data.get("rotation", rotation))
    sar = video.get("sample_aspect_ratio", "1:1")
    if round(rotation) % 180 == 90:  # ffmpeg turns the frames upright while decoding
        width, height = height, width
        sar = ":".join(reversed(sar.split(":")))
    if sar.startswith("0:") or sar.endswith(":0") or ":" not in sar:
        sar = "1:1"

    nominal = _fraction(video.get("r_frame_rate"))
    average = _fraction(video.get("avg_frame_rate"))
    fps = nominal or average
    if nominal and average and abs(nominal - average) / nominal > Fraction(1, 100):
        # Variable frame rate: the average keeps the duration, so audio stays in sync.
        fps = average.limit_denominator(1001)
    if fps <= 0:
        raise BodhiError(f"Cannot determine the frame rate of {path}")

    container = data.get("format", {})
    duration = _number(video.get("duration")) or _number(container.get("duration"))
    delay = _number(video.get("start_time")) - _number(container.get("start_time"))
    frames = round(duration * fps) if duration else int(_number(video.get("nb_frames")))

    def tag(name: str) -> str | None:
        value = video.get(name)
        return None if value in (None, "unknown", "reserved") else value

    return VideoInfo(
        path=path,
        width=width,
        height=height,
        fps=fps,
        frame_count=frames,
        duration=duration,
        audio_codecs=tuple(
            s.get("codec_name", "unknown") for s in streams if s.get("codec_type") == "audio"
        ),
        pix_fmt=video.get("pix_fmt", "yuv420p"),
        color_space=tag("color_space"),
        color_primaries=tag("color_primaries"),
        color_transfer=tag("color_transfer"),
        sample_aspect_ratio=sar,
        video_delay=max(0.0, delay),
    )


def _last_line(text: str) -> str:
    lines = [line for line in text.strip().splitlines() if line.strip()]
    return lines[-1] if lines else "unknown ffmpeg error"


def _log_text(log) -> str:
    log.seek(0)
    return log.read().decode("utf-8", "replace")


def read_frames(
    info: VideoInfo, sample_count: int | None = None, start: float = 0.0
) -> Iterator[np.ndarray]:
    """Yield frames as ``height x width x 3`` BGR arrays.

    With ``sample_count``, about that many frames spread evenly over the video
    are returned instead of all of them.
    """
    rate = info.fps
    if sample_count and info.duration and info.frame_count > sample_count:
        rate = Fraction(sample_count / info.duration).limit_denominator(10000)
    # Older and newer ffmpeg versions disagree on the sync flags, so the rate is
    # fixed by a filter that all of them have.
    filters = f"fps={rate},scale=in_color_matrix={info.matrix}:flags=accurate_rnd+full_chroma_int"
    command = [_require("ffmpeg"), "-v", "error", "-nostdin"]
    if start > 0:
        command += ["-ss", f"{start:.3f}"]
    command += ["-i", _source(info.path), "-map", "0:V:0", "-vf", filters]
    command += ["-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]

    shape = (info.height, info.width, 3)
    size = info.height * info.width * 3
    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=log, bufsize=size)
        assert process.stdout is not None
        count = 0
        try:
            while len(data := process.stdout.read(size)) == size:
                count += 1
                yield np.frombuffer(data, np.uint8).reshape(shape)
            code = process.wait()
            message = _log_text(log)
            if code != 0 or count == 0:
                raise BodhiError(f"Failed to decode {info.path}: {_last_line(message)}")
            if message.strip():
                get_logger().warning("ffmpeg reported: %s", _last_line(message))
        finally:
            process.stdout.close()
            if process.poll() is None:
                process.kill()
            process.wait()


def audio_arguments(codecs: tuple[str, ...], extension: str) -> list[str]:
    """Copy audio when the container allows it, otherwise re-encode it."""
    if not codecs:
        return []
    allowed = _AUDIO_COPY.get(extension)
    if allowed is None or all(codec in allowed for codec in codecs):
        return ["-c:a", "copy"]
    encoder = _AUDIO_FALLBACK.get(extension, "aac")
    get_logger().info("Audio %s does not fit in %s, using %s", codecs, extension, encoder)
    return ["-c:a", encoder, "-b:a", "192k"]


def video_arguments(info: VideoInfo, extension: str, crf: int | None, preset: str) -> list[str]:
    """Choose an encoder for the container, at visually lossless quality by default."""
    # 4:2:0 needs even dimensions. 4:4:4 keeps an odd-sized video at its exact size.
    odd = info.width % 2 or info.height % 2
    pixels = ["-pix_fmt", "yuv444p" if odd else "yuv420p"]
    if extension == ".webm":
        quality = str(24 if crf is None else crf)
        arguments = ["-c:v", "libvpx-vp9", "-crf", quality, "-b:v", "0", *pixels]
        return [*arguments, "-row-mt", "1", "-deadline", "good", "-cpu-used", "4"]
    quality = 16 if crf is None else crf
    if quality > 51:
        raise BodhiError(f"crf must be 51 or less for {extension} files")
    arguments = ["-c:v", "libx264", "-crf", str(quality), "-preset", preset, *pixels]
    if extension == ".avi":
        arguments += ["-bf", "0"]  # AVI cannot store the timing that B-frames need
    if extension in {".mp4", ".mov"}:
        arguments += ["-movflags", "+faststart"]
    return arguments


class VideoWriter:
    """Encode frames and add the audio of the source file.

    Use it as a context manager. The output appears under its final name only
    when everything succeeded, so an interrupted run leaves no broken file.
    """

    def __init__(
        self, info: VideoInfo, output: Path, crf: int | None = None, preset: str = "medium"
    ) -> None:
        self.info = info
        self.output = output
        self.partial = output.with_name(f"{output.stem}.partial{output.suffix}")
        extension = output.suffix.lower()

        filters = f"scale=out_color_matrix={info.matrix}:out_range=tv"
        filters += ":flags=accurate_rnd+full_chroma_int"
        filters += f",setsar={info.sample_aspect_ratio.replace(':', '/')}"
        if info.color_space not in _MATRICES:
            # Newer ffmpeg versions label the result as BT.601. Players would then show
            # other colours than for the source, which has no label.
            filters += ",setparams=colorspace=unknown"
        command = [_require("ffmpeg"), "-v", "error", "-y"]
        if info.video_delay > 0.001:
            command += ["-itsoffset", f"{info.video_delay:.6f}"]
        command += ["-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{info.width}x{info.height}"]
        command += ["-framerate", str(info.fps), "-i", "pipe:0", "-i", _source(info.path)]
        command += ["-map", "0:v:0", "-map", "1:a?", "-map_metadata", "1", "-map_chapters", "1"]
        command += ["-vf", filters, *video_arguments(info, extension, crf, preset)]
        for flag, value in (
            ("-colorspace", info.color_space if info.color_space in _MATRICES else None),
            ("-color_primaries", info.color_primaries),
            ("-color_trc", info.color_transfer),
        ):
            if value:
                command += [flag, value]
        command += ["-color_range", "tv", *audio_arguments(info.audio_codecs, extension)]
        command.append(_source(self.partial))
        self._command = command

    def __enter__(self) -> VideoWriter:
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self._log = tempfile.TemporaryFile()
        self._process = subprocess.Popen(self._command, stdin=subprocess.PIPE, stderr=self._log)
        return self

    def write(self, frame: np.ndarray) -> None:
        assert self._process.stdin is not None
        try:
            self._process.stdin.write(np.ascontiguousarray(frame).data)
        except OSError as error:  # ffmpeg has already exited
            raise self._failure() from error

    def _failure(self) -> BodhiError:
        self._process.wait()
        return BodhiError(f"Failed to encode {self.output}: {_last_line(_log_text(self._log))}")

    def __exit__(self, kind, value, traceback) -> None:
        assert self._process.stdin is not None
        try:
            if kind is not None:
                self._process.kill()
            with contextlib.suppress(OSError):
                self._process.stdin.close()
            code = self._process.wait()
            if kind is None:
                if code != 0:
                    raise self._failure()
                self.partial.replace(self.output)
        finally:
            if self._process.poll() is None:
                self._process.kill()
                self._process.wait()
            self._log.close()
            self.partial.unlink(missing_ok=True)
