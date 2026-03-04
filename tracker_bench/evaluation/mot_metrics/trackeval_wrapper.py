"""TrackEval wrapper for MOT metric computation."""

from __future__ import annotations

from pathlib import Path


def run_trackeval(gt_dir: Path, pred_dir: Path, sequences: list[str]) -> dict:
    """Run TrackEval and return parsed metrics."""
    raise NotImplementedError
