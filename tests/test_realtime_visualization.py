from __future__ import annotations

import numpy as np

from src.config import AppConfig
from src.visualization import fusion_depth_motion_view, limit_points_for_render, project_25d_points, resolve_panel_size


def test_visualization_config_defaults_keep_layout_but_cap_panel_width() -> None:
    cfg = AppConfig()

    assert cfg.visualization.panel_width == 640
    assert cfg.visualization.panel_height is None
    assert cfg.visualization.depth_display_mode == "texture"
    assert cfg.pointcloud.max_render_points == 20000


def test_resolve_panel_size_preserves_aspect_when_only_width_is_set() -> None:
    assert resolve_panel_size(1280, 720, panel_width=640, panel_height=None) == (640, 360)


def test_resolve_panel_size_uses_processing_size_when_no_panel_cap_is_set() -> None:
    assert resolve_panel_size(1280, 720, panel_width=None, panel_height=None) == (1280, 720)


def test_limit_points_for_render_keeps_matching_points_and_colors() -> None:
    points = np.arange(30, dtype=np.float32).reshape(10, 3)
    colors = np.arange(30, dtype=np.float32).reshape(10, 3) / 30.0

    limited_points, limited_colors = limit_points_for_render(points, colors, max_points=4)

    assert limited_points.shape == (4, 3)
    assert limited_colors.shape == (4, 3)
    assert np.array_equal(limited_points[0], points[0])
    assert np.array_equal(limited_colors[-1], colors[9])


def test_project_25d_points_preserves_image_vertical_direction() -> None:
    top_point = np.array([[0.0, -0.5, 2.0]], dtype=np.float32)
    bottom_point = np.array([[0.0, 0.5, 2.0]], dtype=np.float32)

    top_xy, _ = project_25d_points(top_point, size=(640, 360), frame_index=0)
    bottom_xy, _ = project_25d_points(bottom_point, size=(640, 360), frame_index=0)

    assert top_xy[0, 1] < bottom_xy[0, 1]


def test_fusion_depth_motion_view_keeps_static_cool_and_motion_warm() -> None:
    depth = np.ones((1, 2), dtype=np.float32) * 0.6
    frame = np.ones((1, 2, 3), dtype=np.uint8) * 120
    speed = np.array([[0.0, 2.0]], dtype=np.float32)

    view = fusion_depth_motion_view(depth, frame, speed, vmax=2.0)

    static_bgr = view[0, 0]
    moving_bgr = view[0, 1]
    assert static_bgr[0] >= static_bgr[2]
    assert moving_bgr[2] > moving_bgr[0]
    assert moving_bgr[2] > static_bgr[2]
