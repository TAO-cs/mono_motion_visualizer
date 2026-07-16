from __future__ import annotations

import json

import numpy as np

from src.config import AppConfig, merge_dict, parse_roi
from src.depth_temporal import DepthStabilizer, warp_array
from src.motion3d import compute_2d_motion_stats, estimate_relative_3d_motion
from src.pointcloud import CameraModel, backproject_grid, build_point_cloud


def test_merge_dict_overrides_nested_values_without_mutating_base() -> None:
    base = {"input": {"width": 640, "height": 384}, "flow": {"backend": "auto"}}
    override = {"input": {"width": 320}}

    merged = merge_dict(base, override)

    assert merged["input"]["width"] == 320
    assert merged["input"]["height"] == 384
    assert base["input"]["width"] == 640


def test_parse_roi_returns_boolean_mask_for_xywh() -> None:
    mask = parse_roi("1,1,2,2", width=4, height=3)

    assert mask.dtype == np.bool_
    assert mask.sum() == 4
    assert mask[1, 1]
    assert not mask[0, 0]


def test_depth_stabilizer_uses_percentiles_and_rejects_nan() -> None:
    stabilizer = DepthStabilizer(current_weight=0.35)
    depth = np.array([[0.0, 1.0, np.nan], [2.0, 3.0, 100.0]], dtype=np.float32)

    stable = stabilizer.update(depth, flow=None, valid_mask=np.isfinite(depth))

    assert stable.dtype == np.float32
    assert np.isfinite(stable).all()
    assert stable.max() <= 10.0
    assert stable[0, 0] <= stable[1, 1]


def test_warp_array_translates_previous_values_with_flow() -> None:
    arr = np.arange(9, dtype=np.float32).reshape(3, 3)
    flow = np.zeros((3, 3, 2), dtype=np.float32)
    flow[..., 0] = 1.0

    warped = warp_array(arr, flow)

    assert warped.shape == arr.shape
    assert np.isclose(warped[1, 1], arr[1, 0])


def test_compute_2d_motion_stats_reports_pixel_frame_units() -> None:
    flow = np.zeros((4, 4, 2), dtype=np.float32)
    flow[..., 0] = 3.0
    flow[..., 1] = 4.0

    stats, speed = compute_2d_motion_stats(flow, min_motion_threshold=0.2)

    assert stats.speed_unit_2d == "pixel/frame"
    assert np.isclose(stats.median_speed, 5.0)
    assert np.isclose(stats.p90_speed, 5.0)
    assert np.isclose(stats.main_direction_deg, np.degrees(np.arctan2(4.0, 3.0)))
    assert speed.shape == (4, 4)


def test_backproject_grid_uses_normalized_non_metric_camera() -> None:
    camera = CameraModel.from_size(width=4, height=2, focal_scale=1.0)
    depth_norm = np.ones((2, 4), dtype=np.float32) * 0.5

    points = backproject_grid(depth_norm, camera, depth_near=0.5, depth_far=1.5)

    assert points.shape == (2, 4, 3)
    assert np.isclose(points[..., 2].mean(), 1.0)


def test_build_point_cloud_samples_pixels_and_rgb_colors() -> None:
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    frame[..., 2] = 255
    depth_norm = np.ones((4, 4), dtype=np.float32)
    camera = CameraModel.from_size(width=4, height=4, focal_scale=0.9)

    points, colors = build_point_cloud(frame, depth_norm, camera, point_step=2)

    assert points.shape == (4, 3)
    assert colors.shape == (4, 3)
    assert np.allclose(colors[:, 0], 1.0)


def test_relative_3d_motion_reports_normalized_units() -> None:
    flow = np.zeros((4, 4, 2), dtype=np.float32)
    flow[..., 0] = 1.0
    z0 = np.ones((4, 4), dtype=np.float32)
    z1 = np.ones((4, 4), dtype=np.float32) * 1.1
    camera = CameraModel.from_size(width=4, height=4, focal_scale=1.0)

    result = estimate_relative_3d_motion(flow, z0, z1, camera, point_step=1)

    assert result.speed_unit_3d == "normalized unit/frame"
    assert result.metric_depth is False
    assert result.median_relative_speed > 0


def test_frame_metrics_json_contains_required_units() -> None:
    cfg = AppConfig()
    payload = cfg.to_run_metadata()

    line = json.dumps(payload)
    decoded = json.loads(line)

    assert decoded["metric_depth"] is False
    assert decoded["speed_unit_2d"] == "pixel/frame"
    assert decoded["speed_unit_3d"] == "normalized unit/frame"
