from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from .utils import import_optional


class CSVTimeseriesWriter:
    fieldnames = [
        "frame",
        "timestamp_sec",
        "median_px_frame",
        "p90_px_frame",
        "p95_px_frame",
        "mean_px_frame",
        "main_direction_deg",
        "valid_vector_ratio",
        "relative_3d_median",
        "processing_fps",
    ]

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open("w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.file, fieldnames=self.fieldnames)
        self.writer.writeheader()

    def write(self, row: dict[str, Any]) -> None:
        self.writer.writerow({key: row.get(key, "") for key in self.fieldnames})
        self.file.flush()

    def close(self) -> None:
        self.file.close()


class JSONLWriter:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open("w", encoding="utf-8")

    def write(self, payload: dict[str, Any]) -> None:
        payload = {
            **payload,
            "speed_unit_2d": "pixel/frame",
            "speed_unit_3d": "normalized unit/frame",
            "metric_depth": False,
            "depth_scale": "Relative, non-metric",
        }
        self.file.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.file.flush()

    def close(self) -> None:
        self.file.close()


class VideoWriter:
    def __init__(self, path: Path, fps: float, size: tuple[int, int]) -> None:
        cv2 = import_optional("cv2")
        if cv2 is None:
            raise RuntimeError("OpenCV is required for video writing.")
        path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(str(path), fourcc, fps, size)
        if not self.writer.isOpened():
            raise RuntimeError(f"Could not open video writer: {path}")
        self.size = size

    def write(self, frame: np.ndarray) -> None:
        if (frame.shape[1], frame.shape[0]) != self.size:
            raise ValueError(f"Video frame size mismatch: got {(frame.shape[1], frame.shape[0])}, expected {self.size}")
        self.writer.write(frame)

    def close(self) -> None:
        self.writer.release()


def write_ply(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    points = np.asarray(points, dtype=np.float32)
    colors = np.clip(np.asarray(colors, dtype=np.float32), 0.0, 1.0)
    if points.shape[0] != colors.shape[0] or points.shape[1] != 3 or colors.shape[1] != 3:
        raise ValueError("PLY points and colors must be Nx3 arrays with matching lengths.")
    rgb = (colors * 255.0).astype(np.uint8)
    with path.open("w", encoding="ascii") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {points.shape[0]}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for p, c in zip(points, rgb):
            f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {int(c[0])} {int(c[1])} {int(c[2])}\n")
