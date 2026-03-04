"""OpenCV legacy tracker wrappers."""

from __future__ import annotations

import numpy as np

from tracker_bench.trackers.base_sot import BaseSingleObjectTracker

try:
    import cv2

    _HAS_LEGACY = hasattr(cv2, "legacy")
except ImportError:
    _HAS_LEGACY = False


def _check_legacy() -> None:
    """Raise if cv2.legacy is not available."""
    if not _HAS_LEGACY:
        raise RuntimeError(
            "cv2.legacy is not available. Install opencv-contrib-python>=4.8: "
            "pip install opencv-contrib-python>=4.8"
        )


class CSRTTracker(BaseSingleObjectTracker):
    """Wrapper for cv2.legacy.TrackerCSRT."""

    def initialize(self, frame: np.ndarray, init_box: list[float]) -> None:
        raise NotImplementedError

    def update(self, frame: np.ndarray) -> tuple[bool, list[float]]:
        raise NotImplementedError

    def reset(self) -> None:
        raise NotImplementedError

    @property
    def name(self) -> str:
        return "csrt"


class KCFTracker(BaseSingleObjectTracker):
    """Wrapper for cv2.legacy.TrackerKCF."""

    def initialize(self, frame: np.ndarray, init_box: list[float]) -> None:
        raise NotImplementedError

    def update(self, frame: np.ndarray) -> tuple[bool, list[float]]:
        raise NotImplementedError

    def reset(self) -> None:
        raise NotImplementedError

    @property
    def name(self) -> str:
        return "kcf"


class MOSSETracker(BaseSingleObjectTracker):
    """Wrapper for cv2.legacy.TrackerMOSSE."""

    def initialize(self, frame: np.ndarray, init_box: list[float]) -> None:
        raise NotImplementedError

    def update(self, frame: np.ndarray) -> tuple[bool, list[float]]:
        raise NotImplementedError

    def reset(self) -> None:
        raise NotImplementedError

    @property
    def name(self) -> str:
        return "mosse"


class MedianFlowTracker(BaseSingleObjectTracker):
    """Wrapper for cv2.legacy.TrackerMedianFlow."""

    def initialize(self, frame: np.ndarray, init_box: list[float]) -> None:
        raise NotImplementedError

    def update(self, frame: np.ndarray) -> tuple[bool, list[float]]:
        raise NotImplementedError

    def reset(self) -> None:
        raise NotImplementedError

    @property
    def name(self) -> str:
        return "medianflow"


class MILTracker(BaseSingleObjectTracker):
    """Wrapper for cv2.legacy.TrackerMIL."""

    def initialize(self, frame: np.ndarray, init_box: list[float]) -> None:
        raise NotImplementedError

    def update(self, frame: np.ndarray) -> tuple[bool, list[float]]:
        raise NotImplementedError

    def reset(self) -> None:
        raise NotImplementedError

    @property
    def name(self) -> str:
        return "mil"
