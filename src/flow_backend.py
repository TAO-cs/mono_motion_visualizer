from __future__ import annotations

import logging
from abc import ABC, abstractmethod

import numpy as np

from .utils import import_optional, is_jetson_like


class OpticalFlowBackend(ABC):
    name: str

    @abstractmethod
    def compute(self, prev_bgr: np.ndarray, curr_bgr: np.ndarray) -> np.ndarray:
        """Return HxWx2 float32 flow in pixel/frame."""


def _require_cv2():
    cv2 = import_optional("cv2")
    if cv2 is None:
        raise RuntimeError(
            "OpenCV is required for optical flow. Install opencv-python on desktop "
            "or python3-opencv on Jetson."
        )
    return cv2


class DISBackend(OpticalFlowBackend):
    name = "dis"

    def __init__(self, preset: str = "medium") -> None:
        cv2 = _require_cv2()
        if not hasattr(cv2, "DISOpticalFlow_create"):
            raise RuntimeError("This OpenCV build does not provide DISOpticalFlow_create.")
        preset_map = {
            "ultrafast": cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST,
            "fast": cv2.DISOPTICAL_FLOW_PRESET_FAST,
            "medium": cv2.DISOPTICAL_FLOW_PRESET_MEDIUM,
        }
        self.cv2 = cv2
        self.algorithm = cv2.DISOpticalFlow_create(preset_map.get(preset.lower(), preset_map["medium"]))

    def compute(self, prev_bgr: np.ndarray, curr_bgr: np.ndarray) -> np.ndarray:
        prev_gray = self.cv2.cvtColor(prev_bgr, self.cv2.COLOR_BGR2GRAY)
        curr_gray = self.cv2.cvtColor(curr_bgr, self.cv2.COLOR_BGR2GRAY)
        flow = self.algorithm.calc(prev_gray, curr_gray, None)
        return np.nan_to_num(flow, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


class FarnebackBackend(OpticalFlowBackend):
    name = "farneback"

    def __init__(self) -> None:
        self.cv2 = _require_cv2()

    def compute(self, prev_bgr: np.ndarray, curr_bgr: np.ndarray) -> np.ndarray:
        prev_gray = self.cv2.cvtColor(prev_bgr, self.cv2.COLOR_BGR2GRAY)
        curr_gray = self.cv2.cvtColor(curr_bgr, self.cv2.COLOR_BGR2GRAY)
        flow = self.cv2.calcOpticalFlowFarneback(
            prev_gray,
            curr_gray,
            None,
            0.5,
            3,
            15,
            3,
            5,
            1.2,
            0,
        )
        return np.nan_to_num(flow, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


class VPIBackend(OpticalFlowBackend):
    name = "vpi"

    def __init__(self) -> None:
        vpi = import_optional("vpi")
        if vpi is None:
            raise RuntimeError("Python VPI module is not importable.")
        if not is_jetson_like():
            raise RuntimeError("VPI backend requested, but this system does not look like Jetson/aarch64.")
        self.vpi = vpi
        raise RuntimeError(
            "Python VPI dense optical flow API is not available in this project build. "
            "Use the reserved C++ extension point for VPI DenseOpticalFlow; falling back is supported."
        )

    def compute(self, prev_bgr: np.ndarray, curr_bgr: np.ndarray) -> np.ndarray:
        raise RuntimeError("VPI backend is not initialized.")


def create_flow_backend(
    requested: str,
    dis_preset: str = "medium",
    logger: logging.Logger | None = None,
) -> OpticalFlowBackend:
    log = logger or logging.getLogger("mono_motion_visualizer.flow")
    requested = requested.lower()
    if requested not in {"auto", "dis", "farneback", "vpi"}:
        raise ValueError("--flow-backend must be auto, dis, farneback, or vpi.")

    candidates = ["vpi", "dis", "farneback"] if requested == "auto" else [requested]
    errors: list[str] = []
    for name in candidates:
        try:
            if name == "vpi":
                backend = VPIBackend()
            elif name == "dis":
                backend = DISBackend(preset=dis_preset)
            else:
                backend = FarnebackBackend()
            log.info("Using optical flow backend: %s", backend.name)
            return backend
        except Exception as exc:
            message = f"{name}: {exc}"
            errors.append(message)
            if requested == name:
                raise RuntimeError(f"Failed to initialize requested flow backend {message}") from exc
            log.warning("Optical flow backend unavailable, trying fallback: %s", message)
    raise RuntimeError("No optical flow backend available. Tried: " + "; ".join(errors))
