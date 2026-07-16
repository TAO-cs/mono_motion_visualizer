from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CameraModel:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    focal_scale: float

    @classmethod
    def from_size(cls, width: int, height: int, focal_scale: float = 0.9) -> "CameraModel":
        if width <= 0 or height <= 0:
            raise ValueError("Camera width and height must be positive.")
        fx = float(focal_scale * width)
        fy = float(focal_scale * width)
        return cls(
            width=width,
            height=height,
            fx=fx,
            fy=fy,
            cx=(width - 1) / 2.0,
            cy=(height - 1) / 2.0,
            focal_scale=focal_scale,
        )


def depth_to_display_z(depth_norm: np.ndarray, depth_near: float, depth_far: float) -> np.ndarray:
    if depth_far <= depth_near:
        raise ValueError("depth_far must be greater than depth_near.")
    clipped = np.clip(np.nan_to_num(depth_norm.astype(np.float32), nan=0.0), 0.0, 1.0)
    return (depth_near + clipped * (depth_far - depth_near)).astype(np.float32)


def backproject_grid(
    depth_norm: np.ndarray,
    camera: CameraModel,
    depth_near: float = 0.5,
    depth_far: float = 5.0,
) -> np.ndarray:
    h, w = depth_norm.shape
    if (w, h) != (camera.width, camera.height):
        raise ValueError("Depth shape does not match camera model size.")
    z = depth_to_display_z(depth_norm, depth_near, depth_far)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    x = (xx - camera.cx) / camera.fx * z
    y = (yy - camera.cy) / camera.fy * z
    return np.stack([x, y, z], axis=-1).astype(np.float32)


def _depth_colors(depth_norm: np.ndarray) -> np.ndarray:
    d = np.clip(depth_norm, 0.0, 1.0)
    return np.stack([d, 1.0 - np.abs(d - 0.5) * 2.0, 1.0 - d], axis=-1).astype(np.float32)


def build_point_cloud(
    bgr_frame: np.ndarray,
    depth_norm: np.ndarray,
    camera: CameraModel,
    point_step: int = 4,
    color_mode: str = "rgb",
    speed: np.ndarray | None = None,
    depth_near: float = 0.5,
    depth_far: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    if point_step <= 0:
        raise ValueError("point_step must be positive.")
    points_grid = backproject_grid(depth_norm, camera, depth_near, depth_far)
    points = points_grid[::point_step, ::point_step].reshape(-1, 3)

    if color_mode == "rgb":
        rgb = bgr_frame[..., ::-1].astype(np.float32) / 255.0
        colors = rgb[::point_step, ::point_step].reshape(-1, 3)
    elif color_mode == "depth":
        colors = _depth_colors(depth_norm)[::point_step, ::point_step].reshape(-1, 3)
    elif color_mode == "speed":
        if speed is None:
            colors = _depth_colors(depth_norm)[::point_step, ::point_step].reshape(-1, 3)
        else:
            max_speed = float(np.nanpercentile(speed[np.isfinite(speed)], 95)) if np.isfinite(speed).any() else 1.0
            s = np.clip(speed / max(max_speed, 1e-6), 0.0, 1.0)
            colors = np.stack([s, 1.0 - s, np.zeros_like(s)], axis=-1)[::point_step, ::point_step].reshape(-1, 3)
    else:
        raise ValueError("pointcloud color_mode must be rgb, depth, or speed.")

    finite = np.isfinite(points).all(axis=1)
    return points[finite].astype(np.float32), np.clip(colors[finite], 0.0, 1.0).astype(np.float32)
