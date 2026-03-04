"""Example custom SOT tracker template.

This is a "StaticTracker" that always returns the initial bounding box.
Use this as a starting point for implementing your own SOT tracker.
"""

from __future__ import annotations

import numpy as np

from tracker_bench.trackers.base_sot import BaseSingleObjectTracker


class StaticTracker(BaseSingleObjectTracker):
    """Static tracker that returns the initialization bbox forever.

    This is a baseline/template tracker. Replace the update() logic
    with your own tracking algorithm.
    """

    def __init__(self) -> None:
        self._init_box: list[float] | None = None

    def initialize(self, frame: np.ndarray, init_box: list[float]) -> None:
        self._init_box = list(init_box)

    def update(self, frame: np.ndarray) -> tuple[bool, list[float]]:
        if self._init_box is None:
            return False, [0.0, 0.0, 0.0, 0.0]
        return True, list(self._init_box)

    def reset(self) -> None:
        self._init_box = None

    @property
    def name(self) -> str:
        return "static"
