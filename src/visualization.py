from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass

import numpy as np

from .motion3d import Motion2DStats, Relative3DMotionStats
from .utils import import_optional, safe_percentile


def _cv2():
    cv2 = import_optional("cv2")
    if cv2 is None:
        raise RuntimeError("OpenCV is required for visualization.")
    return cv2


def put_text(img: np.ndarray, lines: list[str], origin: tuple[int, int] = (12, 24)) -> None:
    cv2 = _cv2()
    x, y = origin
    for line in lines:
        cv2.putText(img, line, (x + 1, y + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
        y += 20


def colorize_depth(depth_norm: np.ndarray) -> np.ndarray:
    cv2 = _cv2()
    d = np.clip(depth_norm, 0.0, 1.0)
    gray = (d * 255).astype(np.uint8)
    return cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)


def fusion_depth_motion_view(
    depth_norm: np.ndarray,
    frame_bgr: np.ndarray,
    speed: np.ndarray,
    vmax: float | None = None,
) -> np.ndarray:
    d = np.clip(np.nan_to_num(depth_norm.astype(np.float32), nan=0.0), 0.0, 1.0)
    if frame_bgr.shape[:2] == d.shape:
        frame_resized = frame_bgr
    else:
        cv2 = _cv2()
        frame_resized = cv2.resize(frame_bgr, (d.shape[1], d.shape[0]), interpolation=cv2.INTER_AREA)
    if speed.shape == d.shape:
        speed_resized = speed.astype(np.float32)
    else:
        cv2 = _cv2()
        speed_resized = cv2.resize(speed.astype(np.float32), (d.shape[1], d.shape[0]), interpolation=cv2.INTER_AREA)

    finite_speed = speed_resized[np.isfinite(speed_resized)]
    if vmax is None:
        vmax = float(np.percentile(finite_speed, 95)) if finite_speed.size else 1.0
    motion = np.clip(np.nan_to_num(speed_resized, nan=0.0) / max(float(vmax), 1e-6), 0.0, 1.0)
    motion_alpha = np.clip((motion - 0.12) / 0.88, 0.0, 1.0) ** 0.75

    b = frame_resized[..., 0].astype(np.float32)
    g = frame_resized[..., 1].astype(np.float32)
    r = frame_resized[..., 2].astype(np.float32)
    gray = (0.114 * b + 0.587 * g + 0.299 * r) / 255.0
    depth_light = np.clip(0.30 + 0.48 * d + 0.22 * gray, 0.0, 1.0)

    cool = np.stack(
        [
            0.72 * depth_light + 0.08,
            0.58 * depth_light + 0.06,
            0.36 * depth_light + 0.04,
        ],
        axis=-1,
    )
    warm = np.stack(
        [
            0.18 * depth_light + 0.05,
            0.46 * depth_light + 0.12,
            0.95 * depth_light + 0.04,
        ],
        axis=-1,
    )
    fused = (1.0 - motion_alpha[..., None]) * cool + motion_alpha[..., None] * warm
    texture = np.repeat(gray[..., None], 3, axis=-1)
    fused = np.clip(0.86 * fused + 0.14 * texture, 0.0, 1.0)
    return (fused * 255.0).astype(np.uint8)


def render_depth_view(
    depth_norm: np.ndarray,
    frame_bgr: np.ndarray | None = None,
    mode: str = "texture",
    speed: np.ndarray | None = None,
) -> np.ndarray:
    cv2 = _cv2()
    mode = mode.lower()
    d = np.clip(np.nan_to_num(depth_norm.astype(np.float32), nan=0.0), 0.0, 1.0)
    if mode == "heatmap":
        return colorize_depth(d)
    if mode == "gray":
        gray = (d * 255).astype(np.uint8)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if frame_bgr is None:
        return colorize_depth(d)
    frame_resized = cv2.resize(frame_bgr, (d.shape[1], d.shape[0]), interpolation=cv2.INTER_AREA)
    if mode == "fusion":
        if speed is None:
            speed = np.zeros_like(d, dtype=np.float32)
        return fusion_depth_motion_view(d, frame_resized, speed)
    if mode == "overlay":
        return cv2.addWeighted(frame_resized, 0.42, colorize_depth(d), 0.58, 0)
    if mode == "texture":
        frame_gray = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        textured = np.clip(0.68 * d + 0.32 * frame_gray, 0.0, 1.0)
        return colorize_depth(textured)
    raise ValueError("depth_display_mode must be heatmap, gray, texture, overlay, or fusion.")


def colorize_speed(speed: np.ndarray, vmax: float) -> np.ndarray:
    cv2 = _cv2()
    s = np.clip(speed / max(vmax, 1e-6), 0.0, 1.0)
    return cv2.applyColorMap((s * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)


def draw_flow_arrows(frame: np.ndarray, flow: np.ndarray, step: int = 24) -> np.ndarray:
    cv2 = _cv2()
    out = frame.copy()
    h, w = frame.shape[:2]
    for y in range(step // 2, h, step):
        for x in range(step // 2, w, step):
            du, dv = flow[y, x]
            if not np.isfinite(du) or not np.isfinite(dv):
                continue
            if float(du * du + dv * dv) < 0.25:
                continue
            cv2.arrowedLine(out, (x, y), (int(round(x + du)), int(round(y + dv))), (0, 255, 255), 1, cv2.LINE_AA, 0, 0.35)
    return out


def overlay_speed_heatmap(frame: np.ndarray, speed: np.ndarray, vmax: float) -> np.ndarray:
    cv2 = _cv2()
    heat = colorize_speed(speed, vmax)
    return cv2.addWeighted(frame, 0.55, heat, 0.45, 0)


def resolve_panel_size(
    processing_width: int,
    processing_height: int,
    panel_width: int | None = 640,
    panel_height: int | None = None,
) -> tuple[int, int]:
    if panel_width is None and panel_height is None:
        return processing_width, processing_height
    if panel_width is None:
        scale = panel_height / processing_height
        panel_width = int(round(processing_width * scale))
    if panel_height is None:
        scale = panel_width / processing_width
        panel_height = int(round(processing_height * scale))
    return max(2, int(panel_width) // 2 * 2), max(2, int(panel_height) // 2 * 2)


def limit_points_for_render(
    points: np.ndarray,
    colors: np.ndarray,
    max_points: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    if max_points is None or max_points <= 0 or points.shape[0] <= max_points:
        return points, colors
    indices = np.linspace(0, points.shape[0] - 1, max_points).astype(np.int64)
    return points[indices], colors[indices]


def project_25d_points(
    points: np.ndarray,
    size: tuple[int, int],
    frame_index: int,
) -> tuple[np.ndarray, np.ndarray]:
    width, height = size
    pts = points.astype(np.float32, copy=True)
    angle_y = np.deg2rad(20.0 + np.sin(frame_index * 0.03) * 5.0)
    angle_x = np.deg2rad(-18.0)
    ry = np.array(
        [[np.cos(angle_y), 0, np.sin(angle_y)], [0, 1, 0], [-np.sin(angle_y), 0, np.cos(angle_y)]],
        dtype=np.float32,
    )
    rx = np.array(
        [[1, 0, 0], [0, np.cos(angle_x), -np.sin(angle_x)], [0, np.sin(angle_x), np.cos(angle_x)]],
        dtype=np.float32,
    )
    rot = pts @ ry.T @ rx.T
    finite = np.isfinite(rot).all(axis=1)
    scale = min(width, height) * 0.36
    xy = np.empty((rot.shape[0], 2), dtype=np.int32)
    safe_rot = np.nan_to_num(rot, nan=0.0, posinf=0.0, neginf=0.0)
    xy[:, 0] = (safe_rot[:, 0] * scale + width * 0.5).astype(np.int32)
    xy[:, 1] = (safe_rot[:, 1] * scale + height * 0.52).astype(np.int32)
    return xy, finite


def _resize_flow(flow: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    cv2 = _cv2()
    width, height = size
    src_h, src_w = flow.shape[:2]
    resized = cv2.resize(flow, (width, height), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    resized[..., 0] *= width / max(src_w, 1)
    resized[..., 1] *= height / max(src_h, 1)
    return resized


def render_25d_pointcloud(
    points: np.ndarray,
    colors: np.ndarray,
    size: tuple[int, int],
    frame_index: int,
    max_points: int | None = 20000,
) -> np.ndarray:
    cv2 = _cv2()
    width, height = size
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[:] = (18, 18, 18)
    if points.size == 0:
        put_text(canvas, ["Pseudo 3D", "No valid points", "Relative, non-metric"], (12, 24))
        return canvas

    points, colors = limit_points_for_render(points, colors, max_points)
    pts = points.astype(np.float32).copy()
    xy, finite = project_25d_points(pts, (width, height), frame_index)
    angle_y = np.deg2rad(20.0 + np.sin(frame_index * 0.03) * 5.0)
    angle_x = np.deg2rad(-18.0)
    ry = np.array(
        [[np.cos(angle_y), 0, np.sin(angle_y)], [0, 1, 0], [-np.sin(angle_y), 0, np.cos(angle_y)]],
        dtype=np.float32,
    )
    rx = np.array(
        [[1, 0, 0], [0, np.cos(angle_x), -np.sin(angle_x)], [0, np.sin(angle_x), np.cos(angle_x)]],
        dtype=np.float32,
    )
    rot = pts @ ry.T @ rx.T
    rot = rot[finite]
    cols = colors[finite]
    xy = xy[finite]
    if rot.size == 0:
        return canvas
    order = np.argsort(rot[:, 2])
    rot = rot[order]
    cols = cols[order]
    xy = xy[order]
    x = xy[:, 0]
    y = xy[:, 1]
    valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    bgr = (np.clip(cols[valid][:, ::-1], 0, 1) * 255).astype(np.uint8)
    canvas[y[valid], x[valid]] = bgr
    put_text(canvas, ["Pseudo 3D", "Relative, non-metric", f"points: {len(rot)}"], (12, 24))
    return canvas


def draw_history_panel(
    history_median: deque[float],
    history_p90: deque[float],
    width: int,
    height: int = 96,
) -> np.ndarray:
    cv2 = _cv2()
    panel = np.zeros((height, width, 3), dtype=np.uint8)
    panel[:] = (24, 24, 24)
    if len(history_median) < 2:
        put_text(panel, ["Speed history: median / p90 (pixel/frame)"], (12, 24))
        return panel
    values = list(history_median) + list(history_p90)
    vmax = max(safe_percentile(values, 95, default=1.0), 1.0)

    def pts(data: deque[float]) -> np.ndarray:
        xs = np.linspace(8, width - 8, len(data))
        ys = height - 12 - np.clip(np.asarray(data) / vmax, 0, 1) * (height - 32)
        return np.stack([xs, ys], axis=1).astype(np.int32)

    cv2.polylines(panel, [pts(history_p90)], False, (0, 180, 255), 2, cv2.LINE_AA)
    cv2.polylines(panel, [pts(history_median)], False, (80, 255, 80), 2, cv2.LINE_AA)
    put_text(panel, ["Speed history: median green, p90 orange (pixel/frame)"], (12, 24))
    return panel


def compose_4panel(
    frame: np.ndarray,
    flow: np.ndarray,
    depth_norm: np.ndarray,
    speed: np.ndarray,
    cloud_view: np.ndarray,
    motion_stats: Motion2DStats,
    relative_stats: Relative3DMotionStats,
    frame_index: int,
    source_fps: float,
    processing_fps: float,
    flow_backend_name: str,
    arrow_step: int,
    history_median: deque[float],
    history_p90: deque[float],
    panel_size: tuple[int, int] | None = None,
    depth_display_mode: str = "texture",
) -> np.ndarray:
    cv2 = _cv2()
    h, w = frame.shape[:2]
    if panel_size is None:
        panel_size = (w, h)
    panel_w, panel_h = panel_size
    frame_panel = cv2.resize(frame, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
    flow_panel = _resize_flow(flow, (panel_w, panel_h))
    depth_panel = cv2.resize(depth_norm, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
    speed_panel = cv2.resize(speed, (panel_w, panel_h), interpolation=cv2.INTER_AREA)

    tl = draw_flow_arrows(frame_panel, flow_panel, arrow_step)
    put_text(
        tl,
        [
            f"frame: {frame_index}",
            f"source FPS: {source_fps:.2f}",
            f"processing FPS: {processing_fps:.2f}",
            f"flow: {flow_backend_name}",
            f"median: {motion_stats.median_speed:.2f} pixel/frame",
            f"p90: {motion_stats.p90_speed:.2f} pixel/frame",
            f"main dir: {motion_stats.main_direction_deg:.1f} deg",
            f"valid: {motion_stats.valid_vector_ratio:.2%}",
        ],
    )
    tr = render_depth_view(depth_panel, frame_panel, mode=depth_display_mode, speed=speed_panel)
    put_text(tr, ["Relative depth", "Non-metric"], (12, 24))

    vmax = max(float(motion_stats.p95_speed), 1.0)
    bl = overlay_speed_heatmap(frame_panel, speed_panel, vmax)
    put_text(bl, ["2D speed", "pixel/frame", f"Relative 3D: {relative_stats.median_relative_speed:.3f}", "normalized unit/frame"], (12, 24))

    br = cv2.resize(cloud_view, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
    top = np.hstack([tl, tr])
    bottom = np.hstack([bl, br])
    grid = np.vstack([top, bottom])
    history = draw_history_panel(history_median, history_p90, width=grid.shape[1])
    return np.vstack([grid, history])


@dataclass
class Open3DViewer:
    enabled: bool
    logger: logging.Logger

    def __post_init__(self) -> None:
        self.o3d = None
        self.vis = None
        self.pcd = None
        if not self.enabled:
            return
        self.o3d = import_optional("open3d")
        if self.o3d is None:
            self.logger.warning("Open3D import failed; interactive 3D view is disabled.")
            self.enabled = False
            return
        try:
            self.vis = self.o3d.visualization.Visualizer()
            if not self.vis.create_window(window_name="mono_motion_visualizer", width=960, height=720):
                raise RuntimeError("create_window returned false")
            self.pcd = self.o3d.geometry.PointCloud()
            self.vis.add_geometry(self.pcd)
        except Exception as exc:
            self.logger.warning("Open3D window unavailable; using OpenCV 2.5D only: %s", exc)
            self.enabled = False

    def update(self, points: np.ndarray, colors: np.ndarray) -> bool:
        if not self.enabled or self.o3d is None or self.vis is None or self.pcd is None:
            return True
        self.pcd.points = self.o3d.utility.Vector3dVector(points.astype(np.float64))
        self.pcd.colors = self.o3d.utility.Vector3dVector(np.clip(colors, 0, 1).astype(np.float64))
        self.vis.update_geometry(self.pcd)
        keep_running = self.vis.poll_events()
        self.vis.update_renderer()
        return bool(keep_running)

    def close(self) -> None:
        if self.vis is not None:
            self.vis.destroy_window()
