"""Interface compliance tests for SOT and MOT trackers."""

import math

import numpy as np
import pytest

from tracker_bench.trackers.examples.my_custom_sot_tracker import StaticTracker
from tracker_bench.trackers.examples.my_custom_mot_tracker import NullMOTTracker


class TestSOTCompliance:
    """SOT tracker interface compliance tests."""

    def test_bbox_shape(self, synthetic_sequence):
        """update() returns bbox with 4 elements."""
        tracker = StaticTracker()
        frame0, bbox0 = synthetic_sequence[0]
        tracker.initialize(frame0, bbox0)

        ok, bbox = tracker.update(synthetic_sequence[1][0])
        assert len(bbox) == 4

    def test_bbox_finite_values(self, synthetic_sequence):
        """Returned bbox contains only finite values."""
        tracker = StaticTracker()
        frame0, bbox0 = synthetic_sequence[0]
        tracker.initialize(frame0, bbox0)

        for frame, _ in synthetic_sequence[1:10]:
            ok, bbox = tracker.update(frame)
            if ok:
                assert all(math.isfinite(v) for v in bbox), f"Non-finite bbox: {bbox}"

    def test_stable_after_reset(self, synthetic_sequence):
        """Tracker is stable after reset and re-initialize."""
        tracker = StaticTracker()
        frame0, bbox0 = synthetic_sequence[0]

        # First run
        tracker.initialize(frame0, bbox0)
        ok1, bbox1 = tracker.update(synthetic_sequence[1][0])

        # Reset and re-init
        tracker.reset()
        tracker.initialize(frame0, bbox0)
        ok2, bbox2 = tracker.update(synthetic_sequence[1][0])

        assert ok1 == ok2
        assert bbox1 == bbox2

    def test_name_is_string(self):
        """Tracker name is a non-empty string."""
        tracker = StaticTracker()
        assert isinstance(tracker.name, str)
        assert len(tracker.name) > 0

    def test_static_returns_init_bbox(self, synthetic_sequence):
        """StaticTracker always returns the init bbox."""
        tracker = StaticTracker()
        frame0, bbox0 = synthetic_sequence[0]
        tracker.initialize(frame0, bbox0)

        for frame, _ in synthetic_sequence[1:5]:
            ok, bbox = tracker.update(frame)
            assert ok is True
            assert bbox == bbox0


class TestMOTCompliance:
    """MOT tracker interface compliance tests."""

    def test_returns_list(self, synthetic_frame):
        """update() returns a list."""
        tracker = NullMOTTracker()
        tracker.initialize({"img_width": 640, "img_height": 480, "fps": 30})
        tracks = tracker.update(synthetic_frame)
        assert isinstance(tracks, list)

    def test_null_returns_empty(self, synthetic_frame):
        """NullMOTTracker returns empty tracks."""
        tracker = NullMOTTracker()
        tracker.initialize({})
        assert tracker.update(synthetic_frame) == []

    def test_finalize_does_not_raise(self, synthetic_frame):
        """finalize() does not raise."""
        tracker = NullMOTTracker()
        tracker.initialize({})
        tracker.update(synthetic_frame)
        tracker.finalize()  # should not raise

    def test_name_is_string(self):
        """Tracker name is a non-empty string."""
        tracker = NullMOTTracker()
        assert isinstance(tracker.name, str)
        assert len(tracker.name) > 0
