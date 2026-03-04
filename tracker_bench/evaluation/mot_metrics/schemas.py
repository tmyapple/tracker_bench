"""Common result schemas for MOT metrics integration."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class MOTSequenceResult:
    """MOT results for a single sequence."""
    sequence_id: str
    predictions: list[dict] = field(default_factory=list)  # frame_id -> list of tracks
    gt_file: str = ""
