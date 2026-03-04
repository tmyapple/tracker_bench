"""Base class for object detectors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class Detection:
    """A single detection result."""
    bbox: list[float]  # [x, y, w, h]
    score: float
    class_id: int


class BaseDetector(ABC):
    """Abstract base class for object detectors."""

    @abstractmethod
    def initialize(self, config: dict) -> None:
        """Initialize detector with configuration.

        Args:
            config: Detector-specific configuration dict.
        """

    @abstractmethod
    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Run detection on a frame.

        Args:
            frame: BGR image as numpy array (H, W, 3).

        Returns:
            List of Detection objects.
        """

    def shutdown(self) -> None:
        """Release detector resources."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Detector name."""
