"""Detector registry for pluggable detector support."""

from __future__ import annotations


class DetectorRegistry:
    """Registry for detector plugins."""

    _detectors: dict[str, type] = {}

    @classmethod
    def register(cls, name: str, detector_cls: type) -> None:
        """Register a detector class by name."""
        cls._detectors[name] = detector_cls

    @classmethod
    def get(cls, name: str) -> type:
        """Get a detector class by name."""
        if name not in cls._detectors:
            raise KeyError(
                f"Unknown detector: {name}. Available: {list(cls._detectors.keys())}"
            )
        return cls._detectors[name]

    @classmethod
    def list(cls) -> list[str]:
        """List registered detector names."""
        return list(cls._detectors.keys())


# Register built-in detectors
from tracker_bench.detectors.yolov8_onnx import YOLOv8OnnxDetector

DetectorRegistry.register("yolov8", YOLOv8OnnxDetector)
