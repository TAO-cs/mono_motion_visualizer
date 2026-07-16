#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

mkdir -p checkpoints
OUT="checkpoints/depth_anything_v2_vits.pth"

if [ -s "$OUT" ]; then
  echo "Checkpoint already exists and is non-empty: $OUT"
  exit 0
fi

URL="https://huggingface.co/depth-anything/Depth-Anything-V2-Small/resolve/main/depth_anything_v2_vits.pth"
echo "Downloading Depth Anything V2 Small checkpoint..."
if command -v curl >/dev/null 2>&1; then
  curl -L "$URL" -o "$OUT"
elif command -v wget >/dev/null 2>&1; then
  wget "$URL" -O "$OUT"
else
  cat <<MSG
curl/wget not found. Please download manually:
  $URL
Save as:
  $OUT
MSG
  exit 1
fi

if [ ! -s "$OUT" ]; then
  echo "Download failed or produced an empty checkpoint: $OUT" >&2
  exit 1
fi

echo "Checkpoint ready: $OUT"
