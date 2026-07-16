#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

ARCH="$(uname -m)"
echo "Architecture: $ARCH"
if [ "$ARCH" != "aarch64" ]; then
  echo "WARNING: this does not look like Jetson aarch64."
fi

if [ -f /etc/nv_tegra_release ]; then
  echo "L4T / JetPack:"
  cat /etc/nv_tegra_release
else
  echo "No /etc/nv_tegra_release found."
fi

if command -v nvcc >/dev/null 2>&1; then
  nvcc --version
else
  echo "nvcc not found. Jetson runtime images may still provide CUDA runtime libraries."
fi

python3 - <<'PY'
import importlib.util
for name in ["torch", "cv2", "numpy", "yaml", "open3d", "vpi"]:
    print(f"{name}: {'OK' if importlib.util.find_spec(name) else 'missing'}")
PY

echo "Installed VPI packages:"
dpkg -l | grep -i vpi || true

cat <<'MSG'

This script does not overwrite Jetson's preinstalled PyTorch.
Install Python dependencies carefully for your JetPack version.

Recommended:
  python3 -m pip install -r requirements.txt --no-deps

If Open3D is unavailable, mono_motion_visualizer will use the OpenCV 2.5D point-cloud panel.
If Python VPI is unavailable or lacks dense optical flow support, flow backend auto mode falls back to DIS, then Farneback.

Clone Depth Anything V2 if needed:
  git clone https://github.com/DepthAnything/Depth-Anything-V2 external/Depth-Anything-V2

Download the vits checkpoint:
  bash scripts/download_weights.sh

MSG
