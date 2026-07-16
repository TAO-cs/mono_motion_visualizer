from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .pointcloud import CameraModel


@dataclass
class Motion2DStats:
    mean_speed: float = 0.0
    median_speed: float = 0.0
    p90_speed: float = 0.0
    p95_speed: float = 0.0
    max_clipped_speed: float = 0.0
    main_direction_deg: float = 0.0
    valid_vector_ratio: float = 0.0
    speed_unit_2d: str = "pixel/frame"

    def to_dict(self) -> dict[str, float | str]:
        return asdict(self)


@dataclass
class Relative3DMotionStats:
    median_relative_speed: float = 0.0
    p90_relative_speed: float = 0.0
    valid_relative_ratio: float = 0.0
    speed_unit_3d: str = "normalized unit/frame"
    metric_depth: bool = False
    note: str = "Relative, non-metric"

    def to_dict(self) -> dict[str, float | str | bool]:
        return asdict(self)


def compute_2d_motion_stats(
    flow: np.ndarray,
    min_motion_threshold: float = 0.2,
    max_motion_threshold: float = 100.0,
    roi_mask: np.ndarray | None = None,
) -> tuple[Motion2DStats, np.ndarray]:
    if flow.ndim != 3 or flow.shape[2] != 2:
        raise ValueError("Flow must have shape HxWx2.")
    du = flow[..., 0].astype(np.float32)
    dv = flow[..., 1].astype(np.float32)
    speed = np.sqrt(du * du + dv * dv).astype(np.float32)
    finite = np.isfinite(du) & np.isfinite(dv) & np.isfinite(speed)
    if roi_mask is not None:
        finite &= roi_mask.astype(bool)
    candidate = speed[finite]
    if candidate.size:
        rolling_limit = float(np.nanpercentile(candidate, 99))
        clipped_limit = min(max_motion_threshold, max(rolling_limit, min_motion_threshold))
    else:
        clipped_limit = max_motion_threshold
    valid = finite & (speed >= min_motion_threshold) & (speed <= clipped_limit)
    values = speed[valid]
    if values.size == 0:
        return Motion2DStats(), np.nan_to_num(speed, nan=0.0, posinf=0.0, neginf=0.0)

    median_du = float(np.median(du[valid]))
    median_dv = float(np.median(dv[valid]))
    direction = float(np.degrees(np.arctan2(median_dv, median_du)))
    stats = Motion2DStats(
        mean_speed=float(np.mean(values)),
        median_speed=float(np.median(values)),
        p90_speed=float(np.percentile(values, 90)),
        p95_speed=float(np.percentile(values, 95)),
        max_clipped_speed=float(np.max(values)),
        main_direction_deg=direction,
        valid_vector_ratio=float(values.size / flow.shape[0] / flow.shape[1]),
    )
    return stats, np.nan_to_num(speed, nan=0.0, posinf=0.0, neginf=0.0)


def bilinear_sample(arr: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h, w = arr.shape
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = x0 + 1
    y1 = y0 + 1
    valid = (x0 >= 0) & (y0 >= 0) & (x1 < w) & (y1 < h)
    x0c = np.clip(x0, 0, w - 1)
    x1c = np.clip(x1, 0, w - 1)
    y0c = np.clip(y0, 0, h - 1)
    y1c = np.clip(y1, 0, h - 1)
    wa = (x1 - x) * (y1 - y)
    wb = (x1 - x) * (y - y0)
    wc = (x - x0) * (y1 - y)
    wd = (x - x0) * (y - y0)
    sampled = arr[y0c, x0c] * wa + arr[y1c, x0c] * wb + arr[y0c, x1c] * wc + arr[y1c, x1c] * wd
    return sampled.astype(np.float32), valid


def _backproject_points(u: np.ndarray, v: np.ndarray, z: np.ndarray, camera: CameraModel) -> np.ndarray:
    x = (u - camera.cx) / camera.fx * z
    y = (v - camera.cy) / camera.fy * z
    return np.stack([x, y, z], axis=-1).astype(np.float32)


def estimate_relative_3d_motion(
    flow: np.ndarray,
    depth_t: np.ndarray,
    depth_t1: np.ndarray,
    camera: CameraModel,
    point_step: int = 4,
    max_relative_motion: float = 2.0,
) -> Relative3DMotionStats:
    h, w = depth_t.shape
    if flow.shape[:2] != (h, w) or depth_t1.shape != (h, w):
        raise ValueError("Flow and depth shapes must match.")
    yy, xx = np.mgrid[0:h:point_step, 0:w:point_step].astype(np.float32)
    du = flow[::point_step, ::point_step, 0].astype(np.float32)
    dv = flow[::point_step, ::point_step, 1].astype(np.float32)
    u1 = xx + du
    v1 = yy + dv
    z0 = depth_t[::point_step, ::point_step].astype(np.float32)
    z1, inside = bilinear_sample(depth_t1.astype(np.float32), u1.reshape(-1), v1.reshape(-1))
    z1 = z1.reshape(u1.shape)
    inside = inside.reshape(u1.shape)
    finite = inside & np.isfinite(z0) & np.isfinite(z1) & (z0 > 0) & (z1 > 0)
    if not finite.any():
        return Relative3DMotionStats()
    p0 = _backproject_points(xx[finite], yy[finite], z0[finite], camera)
    p1 = _backproject_points(u1[finite], v1[finite], z1[finite], camera)
    motion = p1 - p0
    speed = np.linalg.norm(motion, axis=1)
    valid = np.isfinite(speed) & (speed <= max_relative_motion)
    if not valid.any():
        return Relative3DMotionStats()
    values = speed[valid]
    return Relative3DMotionStats(
        median_relative_speed=float(np.median(values)),
        p90_relative_speed=float(np.percentile(values, 90)),
        valid_relative_ratio=float(values.size / speed.size),
    )
