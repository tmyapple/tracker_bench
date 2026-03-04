"""Example custom MOT tracker template.

This is a "NullMOTTracker" that returns empty tracks.
Use this as a starting point for implementing your own MOT tracker.
"""

from __future__ import annotations

import numpy as np

from tracker_bench.trackers.base_mot import BaseMultiObjectTracker, Track


class NullMOTTracker(BaseMultiObjectTracker):
    """Null MOT tracker that returns empty tracks.

    This is a baseline/template tracker. Replace the update() logic
    with your own multi-object tracking algorithm.
    """

    def initialize(self, sequence_meta: dict) -> None:
        pass

    def update(self, frame: np.ndarray) -> list[Track]:
        return []

    def finalize(self) -> None:
        pass

    @property
    def name(self) -> str:
        return "null_mot"
