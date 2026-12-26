# FAQ

**Is my video uploaded anywhere?**
No. Everything runs on your computer. The only network access is the one-time download of the
LaMa model, if you use that engine.

**It says that no watermark was detected.**
Detection needs a picture that moves behind the mark. For a locked-off shot, a very short clip
or a very faint mark, use `--bbox` or `--mask`. You can also try a higher `--sensitivity`.

**It removed the wrong thing.**
Something in the scene stayed in place. Look at the `preview` command, then use a box, or a
lower `--sensitivity`.

**I can still see where the mark was.**
Use a tighter box, or better a mask image. Raise `--dilate` if an outline is left. On detailed
backgrounds, try `--method lama`. Inpainting invents the missing pixels, so a large mark can
never be removed perfectly.

**The watermark moves around. Can it be removed?**
Not automatically. One mask is used for the whole video. You can cut the video where the mark
moves, clean each part with its own box, and join the parts again.

**Does it remove invisible watermarks such as SynthID, or Content Credentials?**
No, that is not a goal of this project. Note that encoding a video again, with this or any
other tool, usually drops embedded Content Credentials (C2PA). Keep the original file if you
need them.

**Am I allowed to remove a watermark?**
That depends on who owns the video, on the terms of the service that made it, and on your
local law. Only edit videos that you own or have permission to edit. Do not present
AI-generated video as real footage, and keep a disclosure where the rules require one.

**Why is the output larger or smaller than the input?**
The video is encoded again. Change the size with `--crf`: a higher number gives a smaller file.

**`ffmpeg was not found`**
Install FFmpeg and open a new terminal. See [installation](installation.md#1-ffmpeg).

**`The lama method needs PyTorch older than 2.16`**
Run `pip install "torch>=2.1,<2.16"`. The [installation page](installation.md#3-the-ai-engine-optional)
explains why.
