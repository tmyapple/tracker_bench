"""Tests for MOT formatter."""

import pytest

from tracker_bench.evaluation.mot_metrics.formatters import write_mot_results, read_mot_results


def test_write_read_roundtrip(tmp_path):
    """Write then read gives same data."""
    preds = [
        {"frame_id": 1, "track_id": 1, "bbox": [100.0, 200.0, 50.0, 60.0], "score": 0.95, "class_id": 0},
        {"frame_id": 1, "track_id": 2, "bbox": [300.0, 200.0, 50.0, 60.0], "score": 0.80, "class_id": 0},
        {"frame_id": 2, "track_id": 1, "bbox": [102.0, 200.0, 50.0, 60.0], "score": 0.90, "class_id": 0},
    ]
    path = tmp_path / "pred.txt"
    write_mot_results(preds, path)

    read_back = read_mot_results(path)
    assert len(read_back) == 3
    assert read_back[0]["frame_id"] == 1
    assert read_back[0]["track_id"] == 1
    assert read_back[0]["bbox"][0] == pytest.approx(100.0, abs=0.1)


def test_write_creates_parent_dirs(tmp_path):
    """write_mot_results creates parent directories."""
    path = tmp_path / "deep" / "nested" / "pred.txt"
    write_mot_results([], path)
    assert path.exists()


def test_read_nonexistent(tmp_path):
    """Reading nonexistent file returns empty."""
    result = read_mot_results(tmp_path / "nope.txt")
    assert result == []
