"""Tests for tracker interface contracts."""

import pytest

from tracker_bench.trackers.base_mot import BaseMultiObjectTracker
from tracker_bench.trackers.base_sot import BaseSingleObjectTracker
from tracker_bench.trackers.registry import TrackerRegistry


def test_sot_abc_cannot_instantiate():
    """BaseSingleObjectTracker cannot be instantiated directly."""
    with pytest.raises(TypeError):
        BaseSingleObjectTracker()


def test_mot_abc_cannot_instantiate():
    """BaseMultiObjectTracker cannot be instantiated directly."""
    with pytest.raises(TypeError):
        BaseMultiObjectTracker()


def test_sot_subclass_must_implement():
    """Subclass must implement all abstract methods."""
    class PartialTracker(BaseSingleObjectTracker):
        @property
        def name(self):
            return "partial"

    with pytest.raises(TypeError):
        PartialTracker()


def test_registry_lists_trackers():
    """TrackerRegistry lists all registered trackers."""
    trackers = TrackerRegistry.list()
    assert "csrt" in trackers
    assert "kcf" in trackers
    assert "mosse" in trackers


def test_registry_sot_check():
    """TrackerRegistry correctly identifies SOT trackers."""
    assert TrackerRegistry.is_sot("csrt")
    assert TrackerRegistry.is_sot("kcf")


def test_registry_unknown_raises():
    """TrackerRegistry raises for unknown tracker."""
    with pytest.raises(KeyError):
        TrackerRegistry.get("nonexistent_tracker")


@pytest.mark.skipif(
    not hasattr(__import__("cv2"), "legacy"),
    reason="cv2.legacy not available",
)
class TestOpenCVWrappers:
    """Tests for OpenCV legacy tracker wrappers."""

    def test_csrt_init_update(self, synthetic_sequence):
        """CSRT tracker initializes and updates."""
        from tracker_bench.trackers.opencv_legacy import CSRTTracker

        tracker = CSRTTracker()
        frame0, bbox0 = synthetic_sequence[0]
        tracker.initialize(frame0, bbox0)

        frame1, _ = synthetic_sequence[1]
        ok, bbox = tracker.update(frame1)
        assert isinstance(ok, bool)
        assert len(bbox) == 4

    def test_kcf_init_update(self, synthetic_sequence):
        """KCF tracker initializes and updates."""
        from tracker_bench.trackers.opencv_legacy import KCFTracker

        tracker = KCFTracker()
        frame0, bbox0 = synthetic_sequence[0]
        tracker.initialize(frame0, bbox0)

        frame1, _ = synthetic_sequence[1]
        ok, bbox = tracker.update(frame1)
        assert isinstance(ok, bool)
        assert len(bbox) == 4

    def test_mosse_init_update(self, synthetic_sequence):
        """MOSSE tracker initializes and updates."""
        from tracker_bench.trackers.opencv_legacy import MOSSETracker

        tracker = MOSSETracker()
        frame0, bbox0 = synthetic_sequence[0]
        tracker.initialize(frame0, bbox0)

        frame1, _ = synthetic_sequence[1]
        ok, bbox = tracker.update(frame1)
        assert isinstance(ok, bool)
        assert len(bbox) == 4

    def test_reset_allows_reinit(self, synthetic_sequence):
        """After reset, tracker can be re-initialized."""
        from tracker_bench.trackers.opencv_legacy import CSRTTracker

        tracker = CSRTTracker()
        frame0, bbox0 = synthetic_sequence[0]
        tracker.initialize(frame0, bbox0)
        tracker.reset()
        # Re-init should work
        tracker.initialize(frame0, bbox0)
        ok, bbox = tracker.update(synthetic_sequence[1][0])
        assert isinstance(ok, bool)

    def test_tracker_name_property(self):
        """Tracker name property returns correct string."""
        from tracker_bench.trackers.opencv_legacy import (
            CSRTTracker,
            KCFTracker,
            MedianFlowTracker,
            MILTracker,
            MOSSETracker,
        )

        assert CSRTTracker().name == "csrt"
        assert KCFTracker().name == "kcf"
        assert MOSSETracker().name == "mosse"
        assert MedianFlowTracker().name == "medianflow"
        assert MILTracker().name == "mil"
