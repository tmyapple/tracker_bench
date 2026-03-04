"""Tests for report generation."""

import csv
import json

import pytest

from tracker_bench.evaluation.reports import (
    generate_csv,
    generate_json,
    generate_markdown,
    generate_per_sequence_csv,
)
from tracker_bench.evaluation.results_schema import (
    DatasetMeta,
    FrameResult,
    ResultsBundle,
    SOTMetrics,
    TrackletResult,
    TrackerMeta,
)


def _make_test_results() -> ResultsBundle:
    """Create a test ResultsBundle with SOT metrics."""
    frames = [
        FrameResult(frame_id=i, iou=0.8, center_error=5.0, elapsed_ms=2.0, ok=True)
        for i in range(10)
    ]
    return ResultsBundle(
        tracker_meta=TrackerMeta(name="csrt"),
        dataset_meta=DatasetMeta(
            name="mot17", split="train", sequences=["SEQ-01"], num_tracklets=1
        ),
        tracklet_results=[
            TrackletResult(track_id=1, sequence_id="SEQ-01", frames=frames)
        ],
        sot_metrics=SOTMetrics(
            mean_iou=0.8,
            success_auc=0.75,
            success_at_50=0.9,
            success_at_75=0.6,
            precision_at_20=0.85,
            precision_at_10=0.7,
            failure_count=1,
            fps=500.0,
            latency_mean_ms=2.0,
            latency_p50_ms=1.8,
            latency_p95_ms=3.0,
            success_curve=[1.0, 0.9, 0.8],
            precision_curve=[0.1, 0.5, 0.8],
        ),
    )


def test_generate_csv(tmp_path):
    """CSV report is valid with expected columns."""
    results = _make_test_results()
    path = tmp_path / "summary.csv"
    generate_csv(results, path)

    with open(path) as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    assert len(rows) == 1
    assert rows[0]["tracker"] == "csrt"
    assert "mean_iou" in rows[0]
    assert "success_auc" in rows[0]


def test_generate_json_valid(tmp_path):
    """JSON report is valid JSON."""
    results = _make_test_results()
    path = tmp_path / "results.json"
    generate_json(results, path)

    with open(path) as f:
        data = json.load(f)
    assert data["tracker_meta"]["name"] == "csrt"
    assert "sot_metrics" in data


def test_generate_markdown(tmp_path):
    """Markdown report contains expected sections."""
    results = _make_test_results()
    path = tmp_path / "summary.md"
    generate_markdown(results, path)

    content = path.read_text()
    assert "# Benchmark Results: csrt" in content
    assert "## SOT Metrics" in content
    assert "Mean IoU" in content


def test_generate_markdown_filter_sot(tmp_path):
    """Markdown with metrics='sot' only shows SOT table."""
    results = _make_test_results()
    path = tmp_path / "summary.md"
    generate_markdown(results, path, metrics="sot")
    content = path.read_text()
    assert "## SOT Metrics" in content


def test_generate_per_sequence_csv(tmp_path):
    """Per-sequence CSV has correct structure."""
    results = _make_test_results()
    path = tmp_path / "per_seq.csv"
    generate_per_sequence_csv(results, path)

    with open(path) as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    assert len(rows) == 1
    assert rows[0]["sequence"] == "SEQ-01"
    assert "mean_iou" in rows[0]
