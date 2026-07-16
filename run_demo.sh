#!/usr/bin/env bash
set -euo pipefail

python -m src.main \
  --input demo.mp4 \
  --flow-backend dis \
  --checkpoint checkpoints/depth_anything_v2_vits.pth \
  --output-dir outputs/demo \
  --display
