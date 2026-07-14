#!/usr/bin/env bash
# Download the Sintel trailer test clip into data/.
# (You already have data/sintel_trailer-1080p.mp4 — this is a convenience/backup
#  and a way to grab the smaller 480p version for faster CPU runs.)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA="$HERE/data"
mkdir -p "$DATA"

# Blender open-movie mirrors. The 1080p is what your results were built on;
# the 480p is ~10x smaller and fine for quick CPU smoke tests. Big Buck Bunny
# is the contrast clip: animated, predominantly hard cuts, tiny 320x180 so it
# processes fast despite being a full ~10-min short.
#
# NOTE: stock macOS ships bash 3.2, which has no associative arrays (`declare -A`).
# We use a plain "name|url" list so this runs on the system bash without upgrading.
PAIRS="
sintel_trailer-1080p.mp4|https://download.blender.org/durian/trailer/sintel_trailer-1080p.mp4
sintel_trailer-480p.mp4|https://download.blender.org/durian/trailer/sintel_trailer-480p.mp4
BigBuckBunny_320x180.mp4|https://download.blender.org/peach/bigbuckbunny_movies/BigBuckBunny_320x180.mp4
"

echo "$PAIRS" | while IFS='|' read -r fnm url; do
  [ -z "$fnm" ] && continue
  dest="$DATA/$fnm"
  if [ -f "$dest" ]; then
    echo "[fetch] already have $fnm"
    continue
  fi
  echo "[fetch] downloading $fnm ..."
  curl -L --fail -o "$dest" "$url" \
    || echo "[fetch] FAILED $fnm (network/allowlist). Download it manually to $dest"
done

echo "[fetch] done. Files in data/:"
ls -lh "$DATA"/*.mp4 2>/dev/null || true
