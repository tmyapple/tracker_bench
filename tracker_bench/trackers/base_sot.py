"""Base class for single-object trackers (SOT)."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class BaseSingleObjectTracker(ABC):
    """Abstract base class for single-object trackers.

    All SOT trackers must implement this interface.
    BBox format: [x, y, w, h] throughout.
    """

    @abstractmethod
    def initialize(self, frame: np.ndarray, init_box: list[float]) -> None:
        """Initialize tracker with first frame and bounding box.

        Args:
            frame: BGR image as numpy array (H, W, 3).
            init_box: Initial bounding box [x, y, w, h].
        """

    @abstractmethod
    def update(self, frame: np.ndarray) -> tuple[bool, list[float]]:
        """Update tracker with new frame.

        Args:
            frame: BGR image as numpy array (H, W, 3).

        Returns:
            Tuple of (success, bbox) where bbox is [x, y, w, h].
            If tracking fails, success is False and bbox may be invalid.
        """

    @abstractmethod
    def reset(self) -> None:
        """Reset tracker state."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Tracker name."""

    @property
    def params(self) -> dict:
        """Tracker parameters."""
        return {}
