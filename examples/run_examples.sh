#!/usr/bin/env bash
# Makes a short demo video with a watermark and runs the main commands on it.
# Usage: examples/run_examples.sh [output folder]
set -euo pipefail

out="${1:-example-output}"
mkdir -p "$out/videos"
demo="$out/videos/demo.mp4"

echo "== Making a demo video"
# The orange block with white bars stands in for a logo.
ffmpeg -v error -y \
  -f lavfi -i "mandelbrot=size=640x360:rate=24:start_scale=1.5:end_scale=0.3:end_pts=120" \
  -f lavfi -i "sine=frequency=330" -t 5 \
  -vf "drawbox=x=520:y=300:w=90:h=36:color=orange@0.7:t=fill,drawbox=x=530:y=308:w=70:h=6:color=white@0.8:t=fill,drawbox=x=530:y=322:w=50:h=6:color=white@0.8:t=fill" \
  -c:v libx264 -crf 16 -pix_fmt yuv420p -c:a aac "$demo"

echo "== Detecting the watermark"
bodhi-unwatermark detect "$demo" --save-mask "$out/mask.png"

echo "== Previewing what will be removed"
bodhi-unwatermark preview "$demo" -o "$out/preview.png" --time 2

echo "== Removing it, detected automatically"
bodhi-unwatermark remove "$demo" -o "$out/auto.mp4" --overwrite

echo "== Removing it with a box"
bodhi-unwatermark remove "$demo" -o "$out/box.mp4" --bbox 516,296,98,44 --overwrite

echo "== Removing it with a mask image and the ns method"
bodhi-unwatermark remove "$demo" -o "$out/mask.mp4" --mask "$out/mask.png" --method ns --overwrite

echo "== Cleaning a folder"
bodhi-unwatermark batch "$out/videos" -o "$out/cleaned" --overwrite

echo "Done. Look in $out"
