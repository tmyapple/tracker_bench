"""Tests for SOT evaluation runner."""

import numpy as np
import pytest

from tracker_bench.config.schema import BenchConfig
from tracker_bench.evaluation.runner_sot import SOTRunner
from tracker_bench.trackers.base_sot import BaseSingleObjectTracker
from tracker_bench.trackers.registry import TrackerRegistry


class MockTracker(BaseSingleObjectTracker):
    """Mock tracker that returns a fixed offset from init bbox."""

    def __init__(self):
        self._init_box = None

    def initialize(self, frame, init_box):
        self._init_box = list(init_box)

    def update(self, frame):
        if self._init_box is None:
            return False, [0, 0, 0, 0]
        # Return slightly shifted bbox
        box = self._init_box.copy()
        box[0] += 1  # shift x by 1
        return True, box

    def reset(self):
        self._init_box = None

    @property
    def name(self):
        return "mock"


# Register mock tracker for tests
TrackerRegistry.register("mock", MockTracker)


def _make_synthetic_dataset(tmp_path, num_frames=30):
    """Create minimal synthetic dataset for runner testing."""
    seq_dir = tmp_path / "train" / "TEST-SEQ"
    (seq_dir / "img1").mkdir(parents=True)
    (seq_dir / "gt").mkdir(parents=True)

    import cv2

    # Write seqinfo
    (seq_dir / "seqinfo.ini").write_text(
        "[Sequence]\nname=TEST-SEQ\nseqLength=30\nimWidth=640\nimHeight=480\nframeRate=30\n"
    )

    # Write GT - single track
    lines = []
    for fid in range(1, num_frames + 1):
        x = 100 + fid
        lines.append(f"{fid},1,{x},100,80,60,1,1,0.9\n")
    (seq_dir / "gt" / "gt.txt").write_text("".join(lines))

    # Write frame images
    for fid in range(1, num_frames + 1):
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.imwrite(str(seq_dir / "img1" / f"{fid:06d}.jpg"), img)

    return tmp_path


def test_sot_runner_with_mock(tmp_path):
    """SOTRunner produces results with mock tracker."""
    ds_root = _make_synthetic_dataset(tmp_path)

    config = BenchConfig(
        mode="sot",
        dataset={
            "name": "mot17",
            "root": str(ds_root),
            "split": "train",
            "sequences": ["TEST-SEQ"],
            "min_tracklet_length": 10,
            "min_visibility": 0.5,
        },
        tracker={"names": ["mock"], "params": {}},
    )

    runner = SOTRunner(config)
    results = runner.run()

    assert results.tracker_meta.name == "mock"
    assert results.dataset_meta.name == "mot17"
    assert len(results.tracklet_results) > 0

    tr = results.tracklet_results[0]
    assert len(tr.frames) > 0
    # First frame should be perfect (init frame)
    assert tr.frames[0].iou == 1.0
    assert tr.frames[0].ok is True


def test_sot_runner_never_stops_early(tmp_path):
    """SOTRunner continues tracking even on failure."""

    class FailingTracker(BaseSingleObjectTracker):
        def __init__(self):
            self._count = 0

        def initialize(self, frame, init_box):
            self._count = 0

        def update(self, frame):
            self._count += 1
            if self._count > 5:
                return False, [0, 0, 0, 0]
            return True, [100, 100, 80, 60]

        def reset(self):
            self._count = 0

        @property
        def name(self):
            return "failing"

    TrackerRegistry.register("failing", FailingTracker)

    ds_root = _make_synthetic_dataset(tmp_path, num_frames=20)
    config = BenchConfig(
        mode="sot",
        dataset={
            "name": "mot17",
            "root": str(ds_root),
            "split": "train",
            "sequences": ["TEST-SEQ"],
            "min_tracklet_length": 10,
            "min_visibility": 0.5,
        },
        tracker={"names": ["failing"], "params": {}},
    )

    runner = SOTRunner(config)
    results = runner.run()

    tr = results.tracklet_results[0]
    # Should have all 20 frames (1 init + 19 updates), never stopped early
    assert len(tr.frames) == 20
    # Some frames should be marked as failed
    failed = [f for f in tr.frames if not f.ok]
    assert len(failed) > 0
