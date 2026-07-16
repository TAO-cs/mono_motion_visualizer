from __future__ import annotations

import logging
import platform
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Iterable


def make_run_id(prefix: str = "run") -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{stamp}"


def setup_logging(log_path: Path | None = None, verbose: bool = True) -> logging.Logger:
    logger = logging.getLogger("mono_motion_visualizer")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    console = logging.StreamHandler()
    console.setLevel(logging.INFO if verbose else logging.WARNING)
    console.setFormatter(formatter)
    logger.addHandler(console)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    return logger


def import_optional(module_name: str):
    try:
        return __import__(module_name)
    except Exception:
        return None


def is_jetson_like() -> bool:
    machine = platform.machine().lower()
    if "aarch64" in machine or "arm64" in machine:
        return True
    return Path("/etc/nv_tegra_release").exists()


class RollingFPS:
    def __init__(self, window: int = 30) -> None:
        self.timestamps: deque[float] = deque(maxlen=window)

    def tick(self) -> float:
        now = time.perf_counter()
        self.timestamps.append(now)
        if len(self.timestamps) < 2:
            return 0.0
        span = self.timestamps[-1] - self.timestamps[0]
        return (len(self.timestamps) - 1) / span if span > 0 else 0.0


def ensure_even_size(width: int, height: int) -> tuple[int, int]:
    return max(2, int(width) // 2 * 2), max(2, int(height) // 2 * 2)


def resolve_processing_size(
    frame_width: int,
    frame_height: int,
    requested_width: int | None,
    requested_height: int | None,
) -> tuple[int, int]:
    if requested_width is None and requested_height is None:
        return ensure_even_size(frame_width, frame_height)
    if requested_width is None:
        scale = requested_height / frame_height
        requested_width = int(round(frame_width * scale))
    if requested_height is None:
        scale = requested_width / frame_width
        requested_height = int(round(frame_height * scale))
    return ensure_even_size(requested_width, requested_height)


def safe_percentile(values: Iterable[float], percentile: float, default: float = 1.0) -> float:
    import numpy as np

    arr = np.asarray(list(values), dtype=np.float32)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return default
    return float(np.percentile(arr, percentile))
