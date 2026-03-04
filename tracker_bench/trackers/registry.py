"""Tracker registry for pluggable tracker support."""

from __future__ import annotations

from typing import Union

from tracker_bench.trackers.base_mot import BaseMultiObjectTracker
from tracker_bench.trackers.base_sot import BaseSingleObjectTracker

TrackerType = Union[type[BaseSingleObjectTracker], type[BaseMultiObjectTracker]]


class TrackerRegistry:
    """Registry for tracker plugins (SOT and MOT)."""

    _trackers: dict[str, TrackerType] = {}

    @classmethod
    def register(cls, name: str, tracker_cls: TrackerType) -> None:
        """Register a tracker class by name."""
        cls._trackers[name] = tracker_cls

    @classmethod
    def get(cls, name: str) -> TrackerType:
        """Get a tracker class by name."""
        if name not in cls._trackers:
            raise KeyError(f"Unknown tracker: {name}. Available: {list(cls._trackers.keys())}")
        return cls._trackers[name]

    @classmethod
    def list(cls) -> list[str]:
        """List registered tracker names."""
        return list(cls._trackers.keys())

    @classmethod
    def is_sot(cls, name: str) -> bool:
        """Check if a registered tracker is SOT."""
        tracker_cls = cls.get(name)
        return issubclass(tracker_cls, BaseSingleObjectTracker)

    @classmethod
    def is_mot(cls, name: str) -> bool:
        """Check if a registered tracker is MOT."""
        tracker_cls = cls.get(name)
        return issubclass(tracker_cls, BaseMultiObjectTracker)


# Register built-in SOT trackers
from tracker_bench.trackers.opencv_legacy import (
    CSRTTracker,
    KCFTracker,
    MOSSETracker,
    MedianFlowTracker,
    MILTracker,
)

TrackerRegistry.register("csrt", CSRTTracker)
TrackerRegistry.register("kcf", KCFTracker)
TrackerRegistry.register("mosse", MOSSETracker)
TrackerRegistry.register("medianflow", MedianFlowTracker)
TrackerRegistry.register("mil", MILTracker)
