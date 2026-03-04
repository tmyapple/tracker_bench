"""MOTChallenge dataset reader and GT parser."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class FrameAnnotation:
    """Single frame annotation from GT."""
    frame_id: int
    track_id: int
    bbox: list[float]  # [x, y, w, h]
    confidence: float = 1.0
    class_id: int = 1
    visibility: float = 1.0


@dataclass
class Tracklet:
    """Single identity tracklet extracted from GT."""
    track_id: int
    sequence_id: str
    annotations: list[FrameAnnotation] = field(default_factory=list)
    start_frame: int = 0
    end_frame: int = 0

    @property
    def length(self) -> int:
        return len(self.annotations)


@dataclass
class Sequence:
    """A single MOTChallenge sequence."""
    seq_id: str
    root: Path
    img_dir: Path
    gt_file: Path
    seq_length: int = 0
    img_width: int = 0
    img_height: int = 0
    fps: int = 30
    detector: str = ""


@dataclass
class SequenceData:
    """Loaded sequence with frames and annotations."""
    sequence: Sequence
    annotations: list[FrameAnnotation] = field(default_factory=list)
    tracklets: dict[int, Tracklet] = field(default_factory=dict)


class MOTChallengeDataset:
    """MOTChallenge dataset reader."""

    def __init__(self, root: Path, split: str = "train") -> None:
        self.root = Path(root)
        self.split = split

    def list_sequences(self) -> list[Sequence]:
        """List available sequences."""
        raise NotImplementedError

    def load_sequence(self, seq_id: str) -> SequenceData:
        """Load a sequence with GT annotations."""
        raise NotImplementedError

    def get_frame(self, seq_id: str, frame_id: int) -> np.ndarray:
        """Load a single frame image."""
        raise NotImplementedError

    def get_tracklets(
        self, seq_id: str, min_length: int = 60, min_visibility: float = 0.5
    ) -> list[Tracklet]:
        """Extract SOT tracklets from GT annotations."""
        raise NotImplementedError

    def select_best_detector(self, seq_id: str) -> str:
        """Auto-select best detector variant by IoU with GT."""
        raise NotImplementedError
