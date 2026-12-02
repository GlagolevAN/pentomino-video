#!/usr/bin/env bash
# Fetch the source clip into data/. The video itself is not committed.
# The URL is deliberately not stored here: pass it explicitly,
#   URL='...' ./scripts/download.sh
set -euo pipefail

URL="${URL:?set URL to the video page you have the rights to use}"
FORMAT="${FORMAT:-default-276-0}"          # 640x480 for this source; override as needed
OUT="${OUT:-data/source.%(ext)s}"

mkdir -p "$(dirname "$OUT")"

if ! python3 -c "import yt_dlp" 2>/dev/null; then
  echo "yt-dlp not importable; install it with:"
  echo "  python3 -m pip install --target /tmp/opencode/pylibs yt-dlp"
  exit 1
fi

python3 -m yt_dlp -f "$FORMAT" -o "$OUT" --no-progress "$URL"
ffprobe -v error -select_streams v:0 \
  -show_entries stream=width,height,r_frame_rate -show_entries format=duration \
  -of default=nw=1 "$(ls data/source.* | head -1)"
