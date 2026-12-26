from __future__ import annotations

import hashlib
import json
import subprocess
import sys

import numpy as np
import pytest
from conftest import FPS, FRAMES, HEIGHT, WATERMARK_BOX, WIDTH, encode, psnr, scene
from typer.testing import CliRunner

from bodhi_unwatermark import process_batch, process_video
from bodhi_unwatermark.cli import app
from bodhi_unwatermark.config import BBox, Config
from bodhi_unwatermark.inpainters import (
    Inpainter,
    available_inpainters,
    create_inpainter,
    lama_inpainter,
    register_inpainter,
)
from bodhi_unwatermark.pipeline import clean_frames as inpaint_frames
from bodhi_unwatermark.utils import BodhiError
from bodhi_unwatermark.video_io import audio_arguments, probe, read_frames

BOX = Config(bbox=(BBox(*WATERMARK_BOX),))
VP9 = ("-c:v", "libvpx-vp9", "-crf", "20", "-b:v", "0", "-cpu-used", "8", "-deadline", "realtime")


def region(frame):
    x, y, w, h = WATERMARK_BOX
    return frame[y : y + h, x : x + w]


def audio_hash(path):
    command = ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a", "-c", "copy"]
    return subprocess.run([*command, "-f", "md5", "-"], capture_output=True, check=True).stdout


def test_detects_and_removes_the_watermark(tmp_path, marked_video, clean_frames, marked_frames):
    calls = []
    output = process_video(
        marked_video, tmp_path / "out.mp4", progress=lambda done, total: calls.append((done, total))
    )
    before, after = probe(marked_video), probe(output)
    assert (after.width, after.height, after.fps) == (WIDTH, HEIGHT, FPS)
    assert after.audio_codecs == before.audio_codecs == ("aac",)
    assert audio_hash(output) == audio_hash(marked_video)
    assert calls[-1] == (FRAMES, FRAMES)
    assert [done for done, _ in calls][:FRAMES] == list(range(1, FRAMES + 1))

    result = list(read_frames(after))
    assert len(result) == FRAMES
    was = np.mean(
        [psnr(region(a), region(b)) for a, b in zip(marked_frames, clean_frames, strict=False)]
    )
    now = np.mean([psnr(region(a), region(b)) for a, b in zip(result, clean_frames, strict=False)])
    assert now > was + 4
    # The rest of the picture only goes through one more high quality encode.
    source = list(read_frames(before))
    top = [psnr(a[:130], b[:130]) for a, b in zip(result, source, strict=False)]
    assert min(top) > 35
    assert list(tmp_path.iterdir()) == [output]


@pytest.mark.parametrize(
    ("extension", "audio", "options"),
    [
        (".mov", "pcm_s16le", ()),
        (".mkv", "flac", ()),
        (".avi", "libmp3lame", ("-c:v", "mpeg4", "-q:v", "2")),
        (".webm", "libopus", VP9),
    ],
)
def test_every_container(tmp_path, marked_frames, extension, audio, options):
    source = encode(tmp_path / f"in{extension}", marked_frames, *options, audio=audio)
    output = process_video(source, tmp_path / f"out{extension}", BOX)
    before, after = probe(source), probe(output)
    assert (after.width, after.height, after.fps) == (WIDTH, HEIGHT, FPS)
    assert after.audio_codecs == before.audio_codecs
    assert len(list(read_frames(after))) == len(list(read_frames(before)))


def test_audio_is_converted_when_the_container_needs_it(tmp_path, marked_video):
    output = process_video(marked_video, tmp_path / "out.webm", BOX)
    assert probe(output).audio_codecs == ("opus",)
    assert audio_arguments(("aac",), ".mp4") == ["-c:a", "copy"]
    assert audio_arguments((), ".mp4") == []


def test_video_without_audio(tmp_path, marked_frames):
    source = encode(tmp_path / "in.mp4", marked_frames, audio=None)
    assert probe(process_video(source, config=BOX)).audio_codecs == ()
    assert (tmp_path / "in_clean.mp4").is_file()


def test_odd_dimensions_are_kept(tmp_path):
    frames = scene(8, width=161, height=91)
    options = ("-pix_fmt", "yuv444p")
    source = encode(tmp_path / "in.mp4", frames, *options, audio=None)
    info = probe(process_video(source, config=Config(bbox="5,5,20,10")))
    assert (info.width, info.height) == (161, 91)


def test_rotated_phone_video_is_upright(tmp_path, marked_video):
    source = tmp_path / "in.mov"
    command = ["ffmpeg", "-v", "error", "-display_rotation", "90", "-i", str(marked_video)]
    if subprocess.run([*command, "-c", "copy", str(source)]).returncode:
        pytest.skip("This ffmpeg cannot write rotation")
    info = probe(source)
    assert (info.width, info.height) == (HEIGHT, WIDTH)
    result = probe(process_video(source, config=Config(bbox="5,5,20,10")))
    assert (result.width, result.height) == (HEIGHT, WIDTH)


def test_variable_frame_rate_keeps_the_duration(tmp_path, marked_frames):
    # The second half plays at half speed.
    timing = f"setpts='if(lt(N,24),N,24+(N-24)*2)/{FPS}/TB'"
    source = encode(
        tmp_path / "in.mkv", marked_frames, "-vf", timing, "-fps_mode", "vfr", audio=None
    )
    output = process_video(source, config=BOX)
    assert probe(output).duration == pytest.approx(probe(source).duration, abs=0.1)


@pytest.mark.parametrize("matrix", ["bt709", "smpte170m", None])
def test_colours_do_not_shift(tmp_path, matrix):
    frames = [np.full((64, 64, 3), (40, 90, 200), np.uint8)] * 6
    options = []
    if matrix:
        name = "bt601" if matrix == "smpte170m" else matrix
        options = ["-vf", f"scale=out_color_matrix={name}", "-colorspace", matrix]
    source = encode(tmp_path / "in.mp4", frames, *options, audio=None)
    info = probe(source)
    assert info.color_space == matrix
    output = probe(process_video(source, config=Config(bbox="5,5,10,10")))
    assert output.color_space == matrix
    difference = next(read_frames(output)).astype(int) - next(read_frames(info))
    assert np.abs(difference).max() <= 3


def test_pixels_outside_the_mask_are_untouched(marked_frames):
    mask = np.zeros((HEIGHT, WIDTH), np.uint8)
    mask[20:40, 30:60] = 255

    class Painter(Inpainter):
        def inpaint(self, frame, mask):
            return np.zeros_like(frame)

    result = next(inpaint_frames(marked_frames[:1], mask, [(0, 0, 100, 80)], Painter()))
    assert not result[mask > 0].any()
    assert (result[mask == 0] == marked_frames[0][mask == 0]).all()


@pytest.mark.parametrize("method", ["telea", "ns"])
def test_opencv_engines(method):
    frame = np.full((40, 40, 3), 120, np.uint8)
    mask = np.zeros((40, 40), np.uint8)
    mask[10:20, 10:20] = 255
    frame[mask > 0] = 255
    engine = create_inpainter(Config(method=method))
    try:
        for result in engine.inpaint_batch([frame, frame], mask):
            assert np.abs(result.astype(int) - 120).max() <= 2
    finally:
        engine.close()


def test_custom_engine(tmp_path, marked_video, monkeypatch):
    monkeypatch.setattr("bodhi_unwatermark.inpainters._REGISTRY", {})

    class Black(Inpainter):
        batch_size = 5

        def inpaint(self, frame, mask):
            return np.zeros_like(frame)

    register_inpainter("black", lambda config: Black())
    assert available_inpainters() == ["black"]
    config = BOX.merged(method="black")
    output = process_video(marked_video, tmp_path / "out.mp4", config)
    assert region(next(read_frames(probe(output))))[4:-4, 4:-4].mean() < 5


def test_unknown_engine():
    with pytest.raises(BodhiError, match="Unknown method"):
        create_inpainter(Config(method="magic"))


def test_lama_without_pytorch_explains_what_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(BodhiError, match=r"bodhi-unwatermark\[ai\]"):
        create_inpainter(Config(method="lama"))


def test_model_download_is_verified(tmp_path, monkeypatch):
    monkeypatch.setenv("BODHI_CACHE_DIR", str(tmp_path / "cache"))
    model = tmp_path / "model.bin"
    model.write_bytes(b"weights")
    with pytest.raises(BodhiError, match="checksum"):
        lama_inpainter.fetch_model(model.as_uri(), "0" * 64)
    assert list((tmp_path / "cache").iterdir()) == []
    good = hashlib.sha256(b"weights").hexdigest()
    assert lama_inpainter.fetch_model(model.as_uri(), good).read_bytes() == b"weights"


def test_failure_leaves_no_partial_file(tmp_path, marked_video):
    class Broken(Inpainter):
        def inpaint(self, frame, mask):
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        process_video(marked_video, tmp_path / "out.mp4", BOX, inpainter=Broken())
    assert list(tmp_path.iterdir()) == []


def test_encoder_errors_are_reported(tmp_path, marked_video):
    config = BOX.merged(preset="warp")
    with pytest.raises(BodhiError, match="Failed to encode"):
        process_video(marked_video, tmp_path / "out.mp4", config)
    assert list(tmp_path.iterdir()) == []


def test_unsafe_paths_are_rejected(tmp_path, marked_video):
    with pytest.raises(BodhiError, match="must not replace"):
        process_video(marked_video, marked_video, BOX.merged(overwrite=True))
    with pytest.raises(BodhiError, match="not found"):
        process_video(tmp_path / "none.mp4", config=BOX)
    with pytest.raises(BodhiError, match="Unsupported"):
        process_video(marked_video, tmp_path / "out.gif", BOX)
    existing = tmp_path / "out.mp4"
    existing.write_bytes(b"keep")
    with pytest.raises(BodhiError, match="already exists"):
        process_video(marked_video, existing, BOX)
    assert existing.read_bytes() == b"keep"


def test_batch(tmp_path, marked_video):
    folder, output = tmp_path / "in", tmp_path / "in" / "clean"
    (folder / "sub").mkdir(parents=True)
    for name in ("a.mp4", "sub/b.mp4"):
        (folder / name).write_bytes(marked_video.read_bytes())
    (folder / "broken.mp4").write_bytes(b"not a video")
    (folder / "notes.txt").write_text("ignored")

    first = process_batch(folder, output, BOX.merged(recursive=True))
    assert [p.name for p in first.done] == ["a.mp4", "b.mp4"]
    assert [p.name for p in first.failed] == ["broken.mp4"]
    assert (output / "sub" / "b.mp4").is_file()

    second = process_batch(folder, output, BOX.merged(recursive=True))
    assert not second.done
    assert [p.name for p in second.skipped] == ["a.mp4", "b.mp4"]


def test_batch_needs_videos_and_another_folder(tmp_path):
    with pytest.raises(BodhiError, match="No videos"):
        process_batch(tmp_path, tmp_path / "out", BOX)
    with pytest.raises(BodhiError, match="must be different"):
        process_batch(tmp_path, tmp_path, BOX)


def test_cli_remove_detect_and_preview(tmp_path, marked_video):
    runner = CliRunner()
    output = tmp_path / "out.mp4"
    result = runner.invoke(
        app, ["remove", str(marked_video), "-o", str(output), "-b", "70%,80%,28%,16%"]
    )
    assert result.exit_code == 0, result.output
    assert output.is_file()

    mask = tmp_path / "mask.png"
    result = runner.invoke(app, ["detect", str(marked_video), "--save-mask", str(mask)])
    assert result.exit_code == 0, result.output
    assert len(json.loads(result.stdout)) == 1

    image = tmp_path / "preview.png"
    options = ["--mask", str(mask), "--time", "1"]
    result = runner.invoke(app, ["preview", str(marked_video), "-o", str(image), *options])
    assert result.exit_code == 0, result.output
    assert image.stat().st_size > 0


def test_module_reports_errors_without_a_traceback(tmp_path):
    command = [sys.executable, "-m", "bodhi_unwatermark", "remove", str(tmp_path / "none.mp4")]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 1
    assert "not found" in result.stderr
    assert "Traceback" not in result.stderr
