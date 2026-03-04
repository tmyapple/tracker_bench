"""Tests for debug mode."""

import csv
from pathlib import Path

import numpy as np
import pytest

from tracker_bench.debug.recorder import DebugRecorder
from tracker_bench.debug.interactive import parse_roi


def test_recorder_writes_csv(tmp_path):
    """Recorder creates per_frame.csv."""
    recorder = DebugRecorder(tmp_path, record_video=False)
    recorder.record_frame(1, [100.0, 200.0, 50.0, 60.0], True, 0.85, 5.0)
    recorder.record_frame(2, [102.0, 200.0, 50.0, 60.0], True, 0.80, 6.0)
    recorder.finalize()

    csv_path = tmp_path / "per_frame.csv"
    assert csv_path.exists()
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    assert len(rows) == 2
    assert rows[0]["frame_id"] == "1"
    assert float(rows[0]["iou"]) == pytest.approx(0.85, abs=0.01)


def test_recorder_writes_video(tmp_path):
    """Recorder creates video file when recording enabled."""
    recorder = DebugRecorder(tmp_path, record_video=True, fps=30, frame_size=(640, 480))
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    recorder.record_frame(1, [100.0, 200.0, 50.0, 60.0], True, 0.85, 5.0)
    recorder.write_video_frame(frame)
    recorder.finalize()

    video_path = tmp_path / "overlay.avi"
    assert video_path.exists()
    assert video_path.stat().st_size > 0


def test_parse_roi_string():
    """Parse ROI from comma-separated string."""
    roi = parse_roi(roi_str="10,20,30,40")
    assert roi == [10.0, 20.0, 30.0, 40.0]


def test_parse_roi_json_file(tmp_path):
    """Parse ROI from JSON file."""
    import json
    roi_file = tmp_path / "roi.json"
    roi_file.write_text(json.dumps([50.0, 60.0, 70.0, 80.0]))
    roi = parse_roi(roi_file=str(roi_file))
    assert roi == [50.0, 60.0, 70.0, 80.0]


def test_parse_roi_json_dict(tmp_path):
    """Parse ROI from JSON dict format."""
    import json
    roi_file = tmp_path / "roi.json"
    roi_file.write_text(json.dumps({"x": 10, "y": 20, "w": 30, "h": 40}))
    roi = parse_roi(roi_file=str(roi_file))
    assert roi == [10.0, 20.0, 30.0, 40.0]


def test_parse_roi_none():
    """No ROI input returns None."""
    assert parse_roi() is None
