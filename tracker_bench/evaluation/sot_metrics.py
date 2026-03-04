"""SOT evaluation metrics: IoU, success/precision curves, consistency."""

from __future__ import annotations

import numpy as np


def compute_iou(bbox1: list[float], bbox2: list[float]) -> float:
    """Compute IoU between two bboxes in [x, y, w, h] format."""
    raise NotImplementedError


def center_error(bbox1: list[float], bbox2: list[float]) -> float:
    """Compute Euclidean center error between two bboxes."""
    raise NotImplementedError


def success_curve(ious: list[float], thresholds: np.ndarray | None = None) -> np.ndarray:
    """Compute success curve (fraction of frames above each IoU threshold)."""
    raise NotImplementedError


def success_auc(ious: list[float]) -> float:
    """Compute Area Under the Success Curve."""
    raise NotImplementedError


def precision_curve(errors: list[float], thresholds: np.ndarray | None = None) -> np.ndarray:
    """Compute precision curve (fraction of frames below each error threshold)."""
    raise NotImplementedError


def compute_sot_metrics(frame_results: list) -> dict:
    """Compute all SOT metrics from per-frame results."""
    raise NotImplementedError
