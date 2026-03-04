"""Tests for metric aggregation."""

import pytest

from tracker_bench.evaluation.aggregations import (
    aggregate_tracklet_metrics,
    aggregate_sequence_metrics,
    _weighted_mean,
)
from tracker_bench.evaluation.results_schema import FrameResult


def test_weighted_mean_simple():
    """Simple weighted mean with equal weights."""
    metrics = [
        {"mean_iou": 0.8, "num_frames": 10},
        {"mean_iou": 0.6, "num_frames": 10},
    ]
    result = _weighted_mean(metrics)
    assert result["mean_iou"] == pytest.approx(0.7)


def test_weighted_mean_unequal():
    """Weighted mean with unequal weights."""
    metrics = [
        {"mean_iou": 0.8, "num_frames": 30},
        {"mean_iou": 0.4, "num_frames": 10},
    ]
    result = _weighted_mean(metrics)
    expected = (0.8 * 30 + 0.4 * 10) / 40
    assert result["mean_iou"] == pytest.approx(expected)


def test_weighted_mean_empty():
    """Empty list returns empty dict."""
    assert _weighted_mean([]) == {}


def test_weighted_mean_nan_handling():
    """NaN values are excluded from mean."""
    metrics = [
        {"mean_iou": 0.8, "num_frames": 10},
        {"mean_iou": float("nan"), "num_frames": 10},
    ]
    result = _weighted_mean(metrics)
    assert result["mean_iou"] == pytest.approx(0.8)


def test_weighted_mean_list_keys():
    """List values (curves) are element-wise averaged."""
    metrics = [
        {"success_curve": [1.0, 0.8, 0.6], "num_frames": 10},
        {"success_curve": [0.8, 0.6, 0.4], "num_frames": 10},
    ]
    result = _weighted_mean(metrics)
    assert len(result["success_curve"]) == 3
    assert result["success_curve"][0] == pytest.approx(0.9)


def test_aggregate_tracklet_metrics():
    """aggregate_tracklet_metrics calls compute_sot_metrics."""
    frames = [
        FrameResult(frame_id=i, iou=0.7, center_error=5.0, elapsed_ms=2.0, ok=True)
        for i in range(10)
    ]
    result = aggregate_tracklet_metrics(frames)
    assert "mean_iou" in result
    assert result["mean_iou"] == pytest.approx(0.7)
