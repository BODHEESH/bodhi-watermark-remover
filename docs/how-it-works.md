# How it works

```
probe  →  build the mask  →  read frames  →  inpaint around the mask  →  encode, add audio
```

| Step | File |
| --- | --- |
| Orchestration | `pipeline.py` |
| FFmpeg input and output | `video_io.py` |
| Automatic detection | `detector.py` |
| Boxes, mask images, work areas | `mask.py` |
| Engines | `inpainters/` |

## Reading and writing

FFmpeg decodes the video into raw frames that go through a pipe, and a second FFmpeg process
encodes the results and adds the original audio. Nothing is extracted to disk, so long videos
need little space and memory. The YUV matrix of the source is used in both directions, which
avoids the slight colour shift that many OpenCV-based tools cause.

## Detection

When the picture moves, edges in the scene change from frame to frame, but the edges of an
overlay do not.

1. About 60 frames are sampled across the video.
2. The brightness gradient is computed for each frame, and its median over time is taken for every pixel. The scene cancels out, and the overlay stays, even if it is semi-transparent.
3. Pixels must also be consistent: the gradient has to point the same way in most frames.
4. Nearby strokes are joined into regions, so that a word becomes one region.
5. Each region is scored by its size, its position (marks are usually near an edge) and how much the picture around it moves.

If lasting edges are spread all over the frame, the camera is not moving and an overlay cannot
be told apart from the scenery. The detector then reports nothing, because a wrong guess would
damage the video.

The approach is based on the observation in
[On the Effectiveness of Visible Watermarks](https://openaccess.thecvf.com/content_cvpr_2017/html/Dekel_On_the_Effectiveness_CVPR_2017_paper.html)
(Dekel et al., CVPR 2017).

## Inpainting

Only a rectangle around each mark is given to the engine. That is much faster than working on
whole frames. Afterwards only the masked pixels are pasted back, so the rest of the picture is
the same as before, apart from being encoded again.

- `telea` fills the hole from its edge inwards ([Telea, 2004](https://doi.org/10.1080/10867651.2004.10487596)).
- `ns` continues lines of equal brightness into the hole, using ideas from fluid dynamics (Bertalmio et al., 2001).
- `lama` is a neural network with Fourier convolutions that can continue textures ([LaMa](https://github.com/advimman/lama)).

All three treat each frame on its own. On detailed moving backgrounds the filled area can
flicker slightly. Video models avoid this by looking at neighbouring frames.

## Adding an engine

Implement `Inpainter`:

```python
import numpy as np

from bodhi_unwatermark.inpainters import Inpainter


class MyInpainter(Inpainter):
    context = 64  # pixels of picture wanted around the mark

    def inpaint(self, frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """frame: BGR uint8. mask: uint8, 255 where pixels are missing."""
        ...
```

A video model such as ProPainter or E2FGVI overrides `inpaint_batch(frames, mask)` and sets
`batch_size` to the number of consecutive frames it wants. These two are not included. Check
their licenses before you use them, because they restrict commercial use.

Register it in Python:

```python
from bodhi_unwatermark import Config, process_video
from bodhi_unwatermark.inpainters import register_inpainter

register_inpainter("mine", lambda config: MyInpainter())
process_video("video.mp4", config=Config(method="mine"))
```

Or publish it as a package with an entry point. Then `--method mine` works on the command line
as soon as the package is installed:

```toml
[project.entry-points."bodhi_unwatermark.inpainters"]
mine = "my_package:create"   # a function that takes a Config and returns an Inpainter
```
