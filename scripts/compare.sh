#!/usr/bin/env bash
# Side-by-side excerpt: source (left) against a render (right).
#   ./scripts/compare.sh data/source.mp4 out/badapple_auto_seam3.mp4 out/compare.mp4 60 15
set -euo pipefail

SRC="${1:?source video}"
REN="${2:?rendered video}"
OUT="${3:?output file}"
START="${4:-60}"
LEN="${5:-15}"

ffmpeg -y -v error \
  -ss "$START" -t "$LEN" -i "$SRC" \
  -ss "$START" -t "$LEN" -i "$REN" \
  -filter_complex "[0:v]scale=1280:960:flags=neighbor,setsar=1[l];[l][1:v]hstack" \
  -c:v libx264 -crf 20 -pix_fmt yuv420p "$OUT"

echo "$OUT"
