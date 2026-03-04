"""Shared test fixtures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def synthetic_frame() -> np.ndarray:
    """Generate a synthetic BGR frame (480x640) with a white rectangle on black."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    # Draw white rectangle at (100, 100) with size (80, 60)
    frame[100:160, 100:180] = 255
    return frame


@pytest.fixture
def synthetic_sequence() -> list[tuple[np.ndarray, list[float]]]:
    """Generate a synthetic sequence of frames with a moving rectangle.

    Returns list of (frame, gt_bbox) tuples where gt_bbox is [x, y, w, h].
    Rectangle moves 2px right and 1px down each frame.
    """
    frames = []
    x, y, w, h = 100.0, 100.0, 80.0, 60.0
    for i in range(60):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cx, cy = int(x + i * 2), int(y + i * 1)
        frame[cy : cy + int(h), cx : cx + int(w)] = 255
        frames.append((frame, [float(cx), float(cy), w, h]))
    return frames


@pytest.fixture
def sample_config() -> dict:
    """Sample configuration dictionary."""
    return {
        "mode": "sot",
        "dataset": {
            "name": "mot17",
            "split": "train",
            "sequences": [],
            "min_tracklet_length": 60,
            "min_visibility": 0.5,
        },
        "tracker": {
            "names": ["csrt"],
            "params": {},
        },
        "output": {
            "dir": "outputs",
            "formats": ["csv", "json"],
            "plots": True,
            "metrics": "all",
        },
    }


@pytest.fixture
def tmp_output_dir(tmp_path: Path) -> Path:
    """Temporary output directory."""
    out = tmp_path / "outputs"
    out.mkdir()
    return out
