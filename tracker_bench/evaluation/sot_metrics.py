"""SOT evaluation metrics: IoU, success/precision curves, consistency."""

from __future__ import annotations

import math

import numpy as np


def compute_iou(bbox1: list[float], bbox2: list[float]) -> float:
    """Compute IoU between two bboxes in [x, y, w, h] format."""
    x1, y1, w1, h1 = bbox1
    x2, y2, w2, h2 = bbox2

    # Convert to xyxy
    xa1, ya1, xb1, yb1 = x1, y1, x1 + w1, y1 + h1
    xa2, ya2, xb2, yb2 = x2, y2, x2 + w2, y2 + h2

    # Intersection
    ix1 = max(xa1, xa2)
    iy1 = max(ya1, ya2)
    ix2 = min(xb1, xb2)
    iy2 = min(yb1, yb2)

    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)

    area1 = w1 * h1
    area2 = w2 * h2
    union = area1 + area2 - inter

    if union <= 0:
        return 0.0
    return inter / union


def center_error(bbox1: list[float], bbox2: list[float]) -> float:
    """Compute Euclidean center error between two bboxes."""
    cx1 = bbox1[0] + bbox1[2] / 2.0
    cy1 = bbox1[1] + bbox1[3] / 2.0
    cx2 = bbox2[0] + bbox2[2] / 2.0
    cy2 = bbox2[1] + bbox2[3] / 2.0
    return math.sqrt((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2)


def success_curve(ious: list[float], thresholds: np.ndarray | None = None) -> np.ndarray:
    """Compute success curve (fraction of frames above each IoU threshold).

    Returns array of success rates at each threshold from 0 to 1 in steps of 0.05.
    """
    if thresholds is None:
        thresholds = np.arange(0, 1.05, 0.05)
    ious_arr = np.array(ious)
    n = len(ious_arr)
    if n == 0:
        return np.zeros_like(thresholds)
    curve = np.array([np.sum(ious_arr >= t) / n for t in thresholds])
    return curve


def success_auc(ious: list[float]) -> float:
    """Compute Area Under the Success Curve."""
    curve = success_curve(ious)
    return float(np.mean(curve))


def precision_curve(
    errors: list[float], thresholds: np.ndarray | None = None
) -> np.ndarray:
    """Compute precision curve (fraction of frames below each error threshold).

    Returns array of precision rates at each pixel threshold.
    """
    if thresholds is None:
        thresholds = np.arange(0, 51, 1, dtype=np.float64)
    errors_arr = np.array(errors)
    # Filter out inf values
    finite_mask = np.isfinite(errors_arr)
    n = np.sum(finite_mask)
    if n == 0:
        return np.zeros_like(thresholds)
    finite_errors = errors_arr[finite_mask]
    curve = np.array([np.sum(finite_errors <= t) / n for t in thresholds])
    return curve


def compute_sot_metrics(frame_results: list) -> dict:
    """Compute all SOT metrics from per-frame results.

    Args:
        frame_results: List of FrameResult objects (or dicts with iou, center_error, elapsed_ms, ok).

    Returns:
        Dict of metric values compatible with SOTMetrics model.
    """
    if not frame_results:
        return {}

    ious = []
    errors = []
    timings = []

    for fr in frame_results:
        if hasattr(fr, "iou"):
            ious.append(fr.iou)
            errors.append(fr.center_error)
            timings.append(fr.elapsed_ms)
        else:
            ious.append(fr.get("iou", 0.0))
            errors.append(fr.get("center_error", 0.0))
            timings.append(fr.get("elapsed_ms", 0.0))

    s_curve = success_curve(ious)
    p_curve = precision_curve(errors)
    auc = success_auc(ious)

    # Threshold-specific metrics
    ious_arr = np.array(ious)
    s_at_50 = float(np.mean(ious_arr >= 0.5)) if len(ious_arr) > 0 else 0.0
    s_at_75 = float(np.mean(ious_arr >= 0.75)) if len(ious_arr) > 0 else 0.0

    errors_arr = np.array(errors)
    finite_errors = errors_arr[np.isfinite(errors_arr)]
    p_at_20 = float(np.mean(finite_errors <= 20)) if len(finite_errors) > 0 else 0.0
    p_at_10 = float(np.mean(finite_errors <= 10)) if len(finite_errors) > 0 else 0.0

    # Failure count (frames where IoU < 0.1)
    failure_count = int(np.sum(ious_arr < 0.1))

    # Timing stats (exclude first frame which has 0ms)
    track_timings = [t for t in timings if t > 0]
    if track_timings:
        timings_arr = np.array(track_timings)
        fps = 1000.0 / np.mean(timings_arr) if np.mean(timings_arr) > 0 else 0.0
        latency_mean = float(np.mean(timings_arr))
        latency_p50 = float(np.percentile(timings_arr, 50))
        latency_p95 = float(np.percentile(timings_arr, 95))
    else:
        fps = 0.0
        latency_mean = 0.0
        latency_p50 = 0.0
        latency_p95 = 0.0

    return {
        "mean_iou": float(np.mean(ious_arr)),
        "success_auc": auc,
        "success_at_50": s_at_50,
        "success_at_75": s_at_75,
        "precision_at_20": p_at_20,
        "precision_at_10": p_at_10,
        "failure_count": failure_count,
        "fps": fps,
        "latency_mean_ms": latency_mean,
        "latency_p50_ms": latency_p50,
        "latency_p95_ms": latency_p95,
        "success_curve": s_curve.tolist(),
        "precision_curve": p_curve.tolist(),
    }
