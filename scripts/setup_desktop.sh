#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

mkdir -p external checkpoints outputs
if [ ! -d external/Depth-Anything-V2/.git ]; then
  git clone https://github.com/DepthAnything/Depth-Anything-V2 external/Depth-Anything-V2
else
  echo "Depth-Anything-V2 already exists; leaving it unchanged."
fi

cat <<'MSG'

Depth Anything V2 source is ready.
Download the Small/vits checkpoint to:
  checkpoints/depth_anything_v2_vits.pth

You can try:
  bash scripts/download_weights.sh

MSG

python - <<'PY'
import importlib
for name in ["torch", "cv2", "numpy", "yaml"]:
    mod = importlib.import_module(name)
    print(f"{name}: OK ({getattr(mod, '__version__', 'version unknown')})")
PY
