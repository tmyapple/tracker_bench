"""Tests for SOT metrics computation."""

import numpy as np
import pytest

from tracker_bench.evaluation.results_schema import FrameResult
from tracker_bench.evaluation.sot_metrics import (
    compute_sot_metrics,
    precision_curve,
    success_auc,
    success_curve,
)


def test_success_curve_shape():
    """Success curve has expected shape (21 thresholds)."""
    ious = [0.8, 0.6, 0.4, 0.2, 0.9]
    curve = success_curve(ious)
    assert len(curve) == 21  # 0.0, 0.05, 0.10, ..., 1.0


def test_success_curve_perfect():
    """Perfect IoU gives all-ones success curve."""
    ious = [1.0] * 10
    curve = success_curve(ious)
    assert curve[0] == pytest.approx(1.0)  # threshold 0
    assert curve[-1] == pytest.approx(1.0)  # threshold 1.0


def test_success_curve_empty():
    """Empty IoU list gives all-zeros."""
    curve = success_curve([])
    assert all(v == 0.0 for v in curve)


def test_success_auc_bounds():
    """AUC is between 0 and 1."""
    ious = list(np.random.uniform(0, 1, 100))
    auc = success_auc(ious)
    assert 0.0 <= auc <= 1.0


def test_success_auc_perfect():
    """Perfect tracking gives AUC close to 1."""
    auc = success_auc([1.0] * 50)
    assert auc == pytest.approx(1.0)


def test_precision_curve_shape():
    """Precision curve has expected shape (51 thresholds)."""
    errors = [5.0, 10.0, 15.0, 20.0, 25.0]
    curve = precision_curve(errors)
    assert len(curve) == 51  # 0, 1, 2, ..., 50


def test_precision_curve_monotonic():
    """Precision curve is monotonically non-decreasing."""
    errors = list(np.random.uniform(0, 50, 100))
    curve = precision_curve(errors)
    for i in range(1, len(curve)):
        assert curve[i] >= curve[i - 1] - 1e-10


def test_compute_sot_metrics_from_frame_results():
    """compute_sot_metrics returns all expected keys."""
    frames = [
        FrameResult(frame_id=i, iou=0.8, center_error=5.0, elapsed_ms=2.0, ok=True)
        for i in range(20)
    ]
    metrics = compute_sot_metrics(frames)
    assert "mean_iou" in metrics
    assert "success_auc" in metrics
    assert "success_at_50" in metrics
    assert "precision_at_20" in metrics
    assert "fps" in metrics
    assert "success_curve" in metrics
    assert metrics["mean_iou"] == pytest.approx(0.8)
