"""Base class for multi-object trackers (MOT)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class Track:
    """A single tracked object in a frame."""
    track_id: int
    bbox: list[float]  # [x, y, w, h]
    score: float = 1.0
    cls: int = 0


class BaseMultiObjectTracker(ABC):
    """Abstract base class for multi-object trackers.

    All MOT trackers must implement this interface.
    """

    @abstractmethod
    def initialize(self, sequence_meta: dict) -> None:
        """Initialize tracker with sequence metadata.

        Args:
            sequence_meta: Dictionary with sequence info (img_width, img_height, fps, etc.).
        """

    @abstractmethod
    def update(self, frame: np.ndarray) -> list[Track]:
        """Process a new frame and return current tracks.

        Args:
            frame: BGR image as numpy array (H, W, 3).

        Returns:
            List of Track objects for current frame.
        """

    @abstractmethod
    def finalize(self) -> None:
        """Finalize tracking (cleanup, post-processing)."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Tracker name."""

    @property
    def params(self) -> dict:
        """Tracker parameters."""
        return {}
