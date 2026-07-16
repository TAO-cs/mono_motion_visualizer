from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml


@dataclass
class InputConfig:
    source: str = "demo.mp4"
    width: int | None = None
    height: int | None = None
    fallback_fps: float = 25.0
    reconnect_seconds: float = 3.0


@dataclass
class DepthConfig:
    backend: str = "depth_anything_v2"
    encoder: str = "vits"
    checkpoint: str = "checkpoints/depth_anything_v2_vits.pth"
    input_size: int = 384
    interval: int = 3
    invert: bool = False
    current_weight: float = 0.35
    percentile_low: float = 5.0
    percentile_high: float = 95.0


@dataclass
class FlowConfig:
    backend: str = "auto"
    dis_preset: str = "medium"
    min_motion_threshold: float = 0.2
    max_motion_threshold: float = 100.0


@dataclass
class PointCloudConfig:
    point_step: int = 4
    focal_scale: float = 0.9
    depth_near: float = 0.5
    depth_far: float = 5.0
    color_mode: str = "rgb"
    save_interval: int = 30
    max_render_points: int = 20000


@dataclass
class VisualizationConfig:
    arrow_step: int = 24
    history_length: int = 300
    show_window: bool = True
    open3d: bool = False
    panel_width: int | None = 640
    panel_height: int | None = None
    depth_display_mode: str = "texture"


@dataclass
class OutputConfig:
    save_ply: bool = False
    max_frames: int | None = None
    output_dir: str = "outputs"


@dataclass
class AppConfig:
    input: InputConfig = field(default_factory=InputConfig)
    depth: DepthConfig = field(default_factory=DepthConfig)
    flow: FlowConfig = field(default_factory=FlowConfig)
    pointcloud: PointCloudConfig = field(default_factory=PointCloudConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    device: str = "auto"
    roi: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AppConfig":
        return cls(
            input=InputConfig(**data.get("input", {})),
            depth=DepthConfig(**data.get("depth", {})),
            flow=FlowConfig(**data.get("flow", {})),
            pointcloud=PointCloudConfig(**data.get("pointcloud", {})),
            visualization=VisualizationConfig(**data.get("visualization", {})),
            output=OutputConfig(**data.get("output", {})),
            device=data.get("device", "auto"),
            roi=data.get("roi"),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_run_metadata(self) -> dict[str, Any]:
        return {
            "config": self.to_dict(),
            "speed_unit_2d": "pixel/frame",
            "speed_unit_3d": "normalized unit/frame",
            "metric_depth": False,
            "depth_scale": "Relative, non-metric",
        }


def merge_dict(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge_dict(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def load_config(path: Path | str = "configs/default.yaml") -> AppConfig:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return AppConfig.from_dict(data)


def save_config(config: AppConfig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config.to_dict(), f, sort_keys=False)


def parse_roi(roi: str | None, width: int, height: int) -> np.ndarray | None:
    if not roi:
        return None
    parts = [p.strip() for p in roi.split(",")]
    if len(parts) != 4:
        raise ValueError("ROI must be 'x,y,w,h' in processing-frame pixels.")
    try:
        x, y, w, h = [int(float(p)) for p in parts]
    except ValueError as exc:
        raise ValueError("ROI values must be numeric: x,y,w,h") from exc
    if w <= 0 or h <= 0:
        raise ValueError("ROI width and height must be positive.")
    x0 = max(0, min(width, x))
    y0 = max(0, min(height, y))
    x1 = max(0, min(width, x + w))
    y1 = max(0, min(height, y + h))
    if x1 <= x0 or y1 <= y0:
        raise ValueError("ROI is outside the processing frame.")
    mask = np.zeros((height, width), dtype=np.bool_)
    mask[y0:y1, x0:x1] = True
    return mask
