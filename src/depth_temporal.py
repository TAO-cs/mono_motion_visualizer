from __future__ import annotations

from dataclasses import dataclass

import numpy as np


EPS = 1e-6


def _bilinear_sample_2d(arr: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    h, w = arr.shape[:2]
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

    sampled = (
        arr[y0c, x0c] * wa
        + arr[y1c, x0c] * wb
        + arr[y0c, x1c] * wc
        + arr[y1c, x1c] * wd
    )
    return np.where(valid, sampled, np.nan).astype(np.float32)


def warp_array(arr: np.ndarray, flow: np.ndarray | None) -> np.ndarray:
    if flow is None:
        return arr.astype(np.float32, copy=True)
    if arr.shape[:2] != flow.shape[:2] or flow.shape[-1] != 2:
        raise ValueError("Array and flow shape mismatch for warping.")
    h, w = arr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    src_x = xx - flow[..., 0].astype(np.float32)
    src_y = yy - flow[..., 1].astype(np.float32)

    if arr.ndim == 2:
        warped = _bilinear_sample_2d(arr.astype(np.float32), src_x, src_y)
        return np.nan_to_num(warped, nan=0.0, posinf=0.0, neginf=0.0)

    channels = [_bilinear_sample_2d(arr[..., c].astype(np.float32), src_x, src_y) for c in range(arr.shape[2])]
    warped3 = np.stack(channels, axis=-1)
    return np.nan_to_num(warped3, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def normalize_depth(
    depth: np.ndarray,
    valid_mask: np.ndarray | None = None,
    percentile_low: float = 5.0,
    percentile_high: float = 95.0,
    invert: bool = False,
) -> np.ndarray:
    if depth.ndim != 2:
        raise ValueError("Depth must be a single-channel HxW array.")
    clean = np.nan_to_num(depth.astype(np.float32), nan=np.nan, posinf=np.nan, neginf=np.nan)
    mask = np.isfinite(clean)
    if valid_mask is not None:
        mask &= valid_mask.astype(bool)
    values = clean[mask]
    if values.size == 0:
        return np.zeros_like(clean, dtype=np.float32)
    p_low, p_high = np.percentile(values, [percentile_low, percentile_high])
    denom = max(float(p_high - p_low), EPS)
    norm = np.clip((clean - float(p_low)) / denom, 0.0, 1.0)
    if invert:
        norm = 1.0 - norm
    valid_norm = norm[mask & np.isfinite(norm)]
    median = float(np.median(valid_norm)) if valid_norm.size else 1.0
    norm = norm / max(median, EPS)
    norm = np.nan_to_num(norm, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(norm, 0.0, 10.0).astype(np.float32)


@dataclass
class DepthStabilizer:
    current_weight: float = 0.35
    percentile_low: float = 5.0
    percentile_high: float = 95.0
    invert: bool = False

    def __post_init__(self) -> None:
        if not 0.0 <= self.current_weight <= 1.0:
            raise ValueError("current_weight must be in [0, 1].")
        self.previous_stable: np.ndarray | None = None

    def update(
        self,
        depth: np.ndarray,
        flow: np.ndarray | None,
        valid_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        current = normalize_depth(
            depth,
            valid_mask=valid_mask,
            percentile_low=self.percentile_low,
            percentile_high=self.percentile_high,
            invert=self.invert,
        )
        if self.previous_stable is None:
            stable = current
        else:
            warped_previous = warp_array(self.previous_stable, flow)
            stable = self.current_weight * current + (1.0 - self.current_weight) * warped_previous
        stable = np.nan_to_num(stable, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        self.previous_stable = stable
        return stable
