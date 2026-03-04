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


class _OpenCVLegacyTracker(BaseSingleObjectTracker):
    """Base wrapper for cv2.legacy trackers."""

    _cv2_factory = None  # Subclasses set this
    _tracker_name = ""

    def __init__(self) -> None:
        _check_legacy()
        self._tracker = None

    def _create_tracker(self):
        """Create a new cv2.legacy tracker instance."""
        return self._cv2_factory()

    def initialize(self, frame: np.ndarray, init_box: list[float]) -> None:
        self._tracker = self._create_tracker()
        x, y, w, h = init_box
        self._tracker.init(frame, (int(x), int(y), int(w), int(h)))

    def update(self, frame: np.ndarray) -> tuple[bool, list[float]]:
        if self._tracker is None:
            return False, [0.0, 0.0, 0.0, 0.0]
        ok, bbox = self._tracker.update(frame)
        if ok:
            x, y, w, h = bbox
            return True, [float(x), float(y), float(w), float(h)]
        return False, [0.0, 0.0, 0.0, 0.0]

    def reset(self) -> None:
        self._tracker = None

    @property
    def name(self) -> str:
        return self._tracker_name


class CSRTTracker(_OpenCVLegacyTracker):
    """Wrapper for cv2.legacy.TrackerCSRT."""
    _tracker_name = "csrt"

    def _create_tracker(self):
        return cv2.legacy.TrackerCSRT.create()


class KCFTracker(_OpenCVLegacyTracker):
    """Wrapper for cv2.legacy.TrackerKCF."""
    _tracker_name = "kcf"

    def _create_tracker(self):
        return cv2.legacy.TrackerKCF.create()


class MOSSETracker(_OpenCVLegacyTracker):
    """Wrapper for cv2.legacy.TrackerMOSSE."""
    _tracker_name = "mosse"

    def _create_tracker(self):
        return cv2.legacy.TrackerMOSSE.create()


class MedianFlowTracker(_OpenCVLegacyTracker):
    """Wrapper for cv2.legacy.TrackerMedianFlow."""
    _tracker_name = "medianflow"

    def _create_tracker(self):
        return cv2.legacy.TrackerMedianFlow.create()


class MILTracker(_OpenCVLegacyTracker):
    """Wrapper for cv2.legacy.TrackerMIL."""
    _tracker_name = "mil"

    def _create_tracker(self):
        return cv2.legacy.TrackerMIL.create()
