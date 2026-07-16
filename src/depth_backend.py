from __future__ import annotations

import logging
import sys
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from .utils import import_optional


class DepthBackend(ABC):
    name: str

    @abstractmethod
    def predict(self, bgr_frame: np.ndarray) -> np.ndarray:
        """Return HxW float32 relative depth for the input BGR frame."""


class LuminanceDepthBackend(DepthBackend):
    name = "opencv_luminance"

    def predict(self, bgr_frame: np.ndarray) -> np.ndarray:
        if bgr_frame.ndim != 3:
            raise ValueError("Depth input must be a BGR image.")
        b = bgr_frame[..., 0].astype(np.float32)
        g = bgr_frame[..., 1].astype(np.float32)
        r = bgr_frame[..., 2].astype(np.float32)
        return (0.114 * b + 0.587 * g + 0.299 * r).astype(np.float32)


class DepthAnythingV2Backend(DepthBackend):
    name = "depth_anything_v2"

    def __init__(
        self,
        checkpoint: Path | str,
        external_dir: Path | str = "external/Depth-Anything-V2",
        encoder: str = "vits",
        input_size: int = 384,
        device: str = "auto",
        logger: logging.Logger | None = None,
    ) -> None:
        self.logger = logger or logging.getLogger("mono_motion_visualizer.depth")
        self.checkpoint = Path(checkpoint)
        self.external_dir = Path(external_dir)
        self.encoder = encoder
        self.input_size = input_size

        if not self.checkpoint.exists() or self.checkpoint.stat().st_size <= 0:
            raise FileNotFoundError(
                f"Depth Anything V2 checkpoint is missing or empty: {self.checkpoint}. "
                "Download the Small/vits weight to checkpoints/depth_anything_v2_vits.pth "
                "or run scripts/download_weights.sh."
            )
        if not self.external_dir.exists():
            raise FileNotFoundError(
                f"Depth Anything V2 source directory not found: {self.external_dir}. "
                "Clone https://github.com/DepthAnything/Depth-Anything-V2 into external/Depth-Anything-V2."
            )

        torch = import_optional("torch")
        if torch is None:
            raise RuntimeError("PyTorch is required for Depth Anything V2. Install torch for your platform.")
        self.torch = torch
        self.device = self._resolve_device(device)

        sys.path.insert(0, str(self.external_dir.resolve()))
        try:
            from depth_anything_v2.dpt import DepthAnythingV2
        except Exception as exc:
            raise RuntimeError(
                "Could not import official Depth Anything V2 implementation from external/Depth-Anything-V2. "
                "Ensure the repository was cloned without changing its package layout."
            ) from exc

        model_configs = {
            "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
            "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
            "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
            "vitg": {"encoder": "vitg", "features": 384, "out_channels": [1536, 1536, 1536, 1536]},
        }
        if encoder not in model_configs:
            raise ValueError("Depth Anything V2 encoder must be one of: vits, vitb, vitl, vitg.")
        self.model = DepthAnythingV2(**model_configs[encoder])
        state_dict = torch.load(str(self.checkpoint), map_location="cpu")
        self.model.load_state_dict(state_dict)
        self.model = self.model.to(self.device).eval()
        self.logger.info("Loaded Depth Anything V2 encoder=%s on device=%s", encoder, self.device)

    def _resolve_device(self, requested: str) -> str:
        if requested == "auto":
            return "cuda" if self.torch.cuda.is_available() else "cpu"
        if requested == "cuda" and not self.torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false.")
        return requested

    def predict(self, bgr_frame: np.ndarray) -> np.ndarray:
        try:
            with self.torch.inference_mode():
                depth = self.model.infer_image(bgr_frame, self.input_size)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                if self.device == "cuda":
                    self.torch.cuda.empty_cache()
                raise RuntimeError(
                    "CUDA out of memory during depth inference. Try lowering processing resolution, "
                    "increasing depth.interval/depth_interval, or using --device cpu."
                ) from exc
            raise
        if depth.shape[:2] != bgr_frame.shape[:2]:
            cv2 = import_optional("cv2")
            if cv2 is None:
                raise RuntimeError("OpenCV is required to resize depth output to the frame size.")
            depth = cv2.resize(depth, (bgr_frame.shape[1], bgr_frame.shape[0]), interpolation=cv2.INTER_CUBIC)
        return np.nan_to_num(depth.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def create_depth_backend(
    name: str,
    checkpoint: Path | str,
    encoder: str = "vits",
    input_size: int = 384,
    device: str = "auto",
    logger: logging.Logger | None = None,
) -> DepthBackend:
    key = name.lower()
    if key == "depth_anything_v2":
        return DepthAnythingV2Backend(
            checkpoint=checkpoint,
            encoder=encoder,
            input_size=input_size,
            device=device,
            logger=logger,
        )
    if key in {"opencv_luminance", "luminance", "none"}:
        if logger:
            logger.warning("Using non-model luminance depth fallback; output is only for pipeline smoke tests.")
        return LuminanceDepthBackend()
    raise ValueError("--depth-model must be depth_anything_v2 or opencv_luminance.")
