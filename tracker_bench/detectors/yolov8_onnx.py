"""YOLOv8 ONNX detector implementation."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tracker_bench.detectors.base_detector import BaseDetector, Detection


class YOLOv8OnnxDetector(BaseDetector):
    """YOLOv8 detector using ONNX Runtime inference."""

    def __init__(self, model_path: Path | None = None) -> None:
        self.model_path = model_path
        self.session = None

    def initialize(self, config: dict) -> None:
        """Initialize ONNX inference session."""
        raise NotImplementedError

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Run YOLOv8 detection on a frame."""
        raise NotImplementedError

    def shutdown(self) -> None:
        """Release ONNX session."""
        self.session = None

    @property
    def name(self) -> str:
        return "yolov8"
