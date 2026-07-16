# mono_motion_visualizer

`mono_motion_visualizer` processes a fixed monocular camera video, RTSP stream, or USB camera and produces relative depth, dense optical flow, pseudo-3D point clouds, speed statistics, and a 2x2 visualization video.

The project does not train models, does not use SLAM, and does not require physical calibration. All depth and 3D motion outputs are relative and non-metric.

Do not interpret any output as real physical depth, meters, or m/s. The only speed units used by this project are:

- 2D speed: `pixel/frame`
- 3D relative speed: `normalized unit/frame`

## Outputs

Each run writes to `outputs/<run_id>/` or the directory passed by `--output-dir`:

- `visualization_4panel.mp4`: 2x2 panel with source+flow, relative depth, 2D speed heatmap, and pseudo-3D view.
- `depth_video.mp4`: relative depth view. The default `texture` display mode blends Depth Anything V2 depth with image luminance texture for a more familiar visual style.
- `flow_speed_video.mp4`: 2D speed heatmap.
- `speed_timeseries.csv`: per-frame speed time series.
- `frame_metrics.jsonl`: per-frame metrics with unit fields and `"metric_depth": false`.
- `run_config.yaml`: resolved run configuration.
- `run.log`: runtime log.
- `pointcloud/frame_000000.ply`: optional PLY sequence when `--save-ply` is enabled.

## Install On Desktop

```bash
bash scripts/setup_desktop.sh
bash scripts/download_weights.sh
```

The setup script creates `.venv`, installs `requirements.txt`, clones Depth Anything V2 into `external/Depth-Anything-V2`, and verifies `torch`, `opencv`, `numpy`, and `yaml`.

If automatic weight download fails, manually download Depth Anything V2 Small (`vits`) and save it as:

```text
checkpoints/depth_anything_v2_vits.pth
```

## Run Local Video

```bash
python -m src.main \
  --input demo.mp4 \
  --flow-backend dis \
  --checkpoint checkpoints/depth_anything_v2_vits.pth \
  --output-dir outputs/demo \
  --display
```

Processing size is adaptive by default: the first frame's actual size is used. To resize, pass one or both dimensions:

```bash
python -m src.main --input demo.mp4 --width 640 --output-dir outputs/demo_640
```

When only one dimension is provided, aspect ratio is preserved.

## Run RTSP

```bash
python -m src.main \
  --input "rtsp://username:password@camera-ip/Streaming/Channels/101" \
  --flow-backend auto \
  --output-dir outputs/rtsp_demo \
  --no-display
```

RTSP and camera sources attempt reconnects using `input.reconnect_seconds`.

## Jetson Orin Nano

```bash
bash scripts/setup_jetson.sh
python -m src.main \
  --input demo.mp4 \
  --flow-backend auto \
  --checkpoint checkpoints/depth_anything_v2_vits.pth \
  --output-dir outputs/jetson_demo \
  --no-display
```

The Jetson setup script reports architecture, L4T/JetPack, CUDA, PyTorch, VPI packages, and Python `vpi` import status. It does not overwrite Jetson's preinstalled PyTorch and does not compile OpenCV or Open3D without your confirmation.

## VPI Detection

`--flow-backend auto` tries:

1. VPI
2. OpenCV DIS
3. OpenCV Farneback

If Python VPI is missing or the current Python interface does not expose dense optical flow, the program logs the reason and falls back automatically. The C++ extension location is reserved in `src/flow_backend.py`.

## Open3D Optional View

Open3D is optional:

```bash
python -m src.main --input demo.mp4 --open3d --display
```

If Open3D cannot be imported or no graphics environment is available, the program disables the interactive window and still writes the OpenCV-generated MP4 outputs. The OpenCV 2.5D pseudo-3D panel is always the default visualization.

## Configuration

Default config:

```text
configs/default.yaml
```

Important options:

- `input.width` / `input.height`: `null` means adaptive input size.
- `depth.interval`: run Depth Anything every N frames; propagated frames use optical-flow warping.
- `flow.backend`: `auto`, `dis`, `farneback`, or `vpi`.
- `pointcloud.point_step`: pixel sampling stride for pseudo-3D points.
- `pointcloud.max_render_points`: cap the number of pseudo-3D points drawn in the 2x2 panel.
- `visualization.history_length`: number of frames in the speed plot.
- `visualization.panel_width` / `visualization.panel_height`: fixed per-panel output size for the 2x2 view. The visual layout stays the same, but MP4 size and CPU cost stay bounded.
- `visualization.depth_display_mode`: `texture` by default. Available modes are `heatmap`, `gray`, `texture`, `overlay`, and `fusion`. `fusion` keeps static background cool/desaturated and adds warm color mainly where optical-flow speed is high. This changes only how depth is displayed; the underlying depth values remain Depth Anything V2 relative depth when `depth.backend` is `depth_anything_v2`.
- `output.save_ply`: save sampled PLY point clouds.

## Realtime-Friendly 2x2 Output

The 2x2 visualization layout is preserved for desktop, offline, and RTSP use:

- top-left: source frame with sparse optical-flow arrows
- top-right: relative depth
- bottom-left: 2D speed heatmap
- bottom-right: pseudo-3D view
- bottom strip: median and p90 speed history

For realtime use, keep the same output form but cap the processing and panel sizes:

```bash
python -m src.main \
  --input "rtsp://username:password@camera-ip/Streaming/Channels/101" \
  --flow-backend auto \
  --width 640 \
  --panel-width 640 \
  --depth-interval 6 \
  --depth-display-mode texture \
  --point-step 8 \
  --max-cloud-points 20000 \
  --no-save-ply \
  --no-display \
  --output-dir outputs/rtsp_live
```

`--width` controls the processing resolution. `--panel-width` controls each sub-panel in `visualization_4panel.mp4`. If `--panel-height` is omitted, aspect ratio is preserved. This keeps the final four-panel MP4 readable without letting it grow to very large frame sizes.

## Common Problems

Missing checkpoint:

```text
Depth Anything V2 checkpoint is missing or empty
```

Fix:

```bash
bash scripts/download_weights.sh
```

Missing Depth Anything source:

```bash
git clone https://github.com/DepthAnything/Depth-Anything-V2 external/Depth-Anything-V2
```

CUDA out of memory:

- Lower processing size with `--width`.
- Increase `--depth-interval`.
- Use `--device cpu` for a slower fallback.

No VPI:

- Use `--flow-backend auto` or `--flow-backend dis`.
- Check `run.log` to see the actual backend.

No Open3D:

- Ignore it unless you need an interactive point-cloud window.
- MP4 generation does not require Open3D.

## Performance Tips

- Increase `--depth-interval` from `3` to `5` or `8`.
- Use `--width 640` or lower on Jetson when CUDA memory is tight.
- Increase `--point-step` to reduce point-cloud rendering cost.
- Keep `--panel-width 640` for the four-panel MP4; the layout stays the same while encoding remains manageable.
- Keep `--no-save-ply` for live RTSP unless point-cloud files are specifically needed.
- Lower `--max-cloud-points` if the pseudo-3D panel becomes the bottleneck.
- Use `--no-display` on headless systems.
- Prefer `--flow-backend dis` on desktop if VPI is unavailable.

## Tests

```bash
python -m pytest -q
```

The core tests avoid optional GPU and GUI dependencies. Full video processing requires OpenCV, PyTorch, Depth Anything V2 source, and the checkpoint.
