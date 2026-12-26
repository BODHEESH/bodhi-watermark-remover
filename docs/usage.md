# Usage

```
bodhi-unwatermark remove INPUT [-o OUTPUT]      clean one video
bodhi-unwatermark batch FOLDER -o FOLDER        clean every video in a folder
bodhi-unwatermark detect INPUT                  print the detected regions as JSON
bodhi-unwatermark preview INPUT -o IMAGE        show what would be removed
```

Add `--help` to any command for the full list of options.

## Telling it where the watermark is

**Automatically.** Without `--bbox` or `--mask`, the tool looks for an overlay that stays in
place while the picture moves. If it finds none, it stops with a message and does not touch
the video. Check the result on one video before you run a batch:

```bash
bodhi-unwatermark preview video.mp4 -o preview.png --time 3
```

The area to be removed is tinted red. If a faint mark is missed, raise `--sensitivity` from
0.5 towards 1. If scenery is picked up, lower it. More frames (`--samples 150`) can also help.

**With a box.** Give `x,y,width,height`, measured from the top left corner. Percentages work
for videos of different sizes. Repeat the option for several marks.

```bash
bodhi-unwatermark remove video.mp4 -b 1040,640,220,60 -b 20,20,120,40
bodhi-unwatermark remove video.mp4 -b "80%,88%,18%,9%"
```

Keep the box tight. The smaller the area, the better the result.

**With a mask image.** Paint the mark white on a black image of the same size as the video.
This gives the best results for logos and text, because the gaps between letters are kept.
You can start from the detected mask and correct it in an image editor:

```bash
bodhi-unwatermark detect video.mp4 --save-mask mask.png
bodhi-unwatermark remove video.mp4 --mask mask.png
```

If a faint outline stays behind, raise `--dilate`, for example to 6.

## Choosing an engine

```bash
bodhi-unwatermark remove video.mp4 --method ns --radius 6
bodhi-unwatermark remove video.mp4 --method lama --device cuda
```

`telea` and `ns` are fast. `lama` handles textures better, but is much slower without a GPU.
It needs the [AI extra](installation.md#3-the-ai-engine-optional).

## Folders

```bash
bodhi-unwatermark batch videos/ -o cleaned/ --recursive
```

File names and subfolders are kept. A file that already exists in the output folder is
skipped, so you can run the same command again after an interruption. Add `--overwrite` to
redo everything. One bad file does not stop the others. The exit code is 1 if any file failed.

## Output

- The resolution stays the same. So does the frame rate, except that a variable frame rate becomes constant at the average rate.
- Video is encoded as H.264, or VP9 for WebM. `--crf` sets the quality: lower is better, and the default of 16 (24 for WebM) is close to the original.
- Audio is copied unchanged. It is converted only if you change to a container that cannot hold it, such as MP4 to WebM.
- Subtitle tracks are not copied. 10-bit and HDR video is saved with 8 bits per colour.
- The output is written to a temporary `.partial` file first, so a failed run leaves nothing half finished.

## Config files

Put settings that you reuse in a YAML or JSON file:

```yaml
bbox: ["80%,88%,18%,9%"]
method: lama
crf: 14
```

```bash
bodhi-unwatermark batch videos/ -o cleaned/ --config bodhi.yaml
```

Command-line options win over the file.
[examples/sample_config.yaml](../examples/sample_config.yaml) lists every setting.

## Python

```python
from pathlib import Path

from bodhi_unwatermark import BodhiError, Config, process_batch, process_video

config = Config(bbox="80%,88%,18%,9%", method="telea")
try:
    process_video("video.mp4", "clean.mp4", config, progress=lambda done, total: None)
except BodhiError as error:
    print(error)

result = process_batch(Path("videos"), Path("cleaned"), config)
print(result.done, result.skipped, result.failed)
```
