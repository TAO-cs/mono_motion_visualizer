from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np

from .utils import import_optional


class VideoSource:
    def __init__(
        self,
        source: str,
        fallback_fps: float = 25.0,
        reconnect_seconds: float = 3.0,
        logger: logging.Logger | None = None,
    ) -> None:
        self.source = source
        self.fallback_fps = fallback_fps
        self.reconnect_seconds = reconnect_seconds
        self.logger = logger or logging.getLogger("mono_motion_visualizer.video")
        self.cv2 = import_optional("cv2")
        if self.cv2 is None:
            raise RuntimeError("OpenCV is required for video input. Install opencv-python or python3-opencv.")
        self.capture = None
        self.open()

    def _capture_arg(self) -> str | int:
        if self.source.isdigit():
            return int(self.source)
        return self.source

    def open(self) -> None:
        if self.capture is not None:
            self.capture.release()
        arg = self._capture_arg()
        if isinstance(arg, str) and not arg.lower().startswith(("rtsp://", "http://", "https://")):
            if not Path(arg).exists():
                raise FileNotFoundError(f"Input video not found: {arg}")
        self.capture = self.cv2.VideoCapture(arg)
        if not self.capture.isOpened():
            raise RuntimeError(f"Could not open video source: {self.source}")

    @property
    def fps(self) -> float:
        if self.capture is None:
            return self.fallback_fps
        fps = float(self.capture.get(self.cv2.CAP_PROP_FPS) or 0.0)
        return fps if fps > 1e-3 else self.fallback_fps

    @property
    def frame_count(self) -> int:
        if self.capture is None:
            return 0
        return int(self.capture.get(self.cv2.CAP_PROP_FRAME_COUNT) or 0)

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.capture is None:
            self.open()
        ok, frame = self.capture.read()
        if ok and frame is not None:
            return True, frame
        if self.source.lower().startswith(("rtsp://", "http://", "https://")) or self.source.isdigit():
            self.logger.warning("Video source interrupted; reconnecting in %.1f seconds", self.reconnect_seconds)
            time.sleep(self.reconnect_seconds)
            try:
                self.open()
            except Exception as exc:
                self.logger.error("Reconnect failed: %s", exc)
                return False, None
            ok, frame = self.capture.read()
            return bool(ok), frame if ok else None
        return False, None

    def release(self) -> None:
        if self.capture is not None:
            self.capture.release()
            self.capture = None


def resize_frame(frame: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    cv2 = import_optional("cv2")
    if cv2 is None:
        raise RuntimeError("OpenCV is required for resizing frames.")
    width, height = size
    if frame.shape[1] == width and frame.shape[0] == height:
        return frame
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
