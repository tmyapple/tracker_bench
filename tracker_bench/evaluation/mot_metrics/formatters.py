"""Export predictions to MOTChallenge format."""

from __future__ import annotations

from pathlib import Path


def write_mot_results(predictions: list[dict], output_path: Path) -> None:
    """Write predictions in MOTChallenge format (frame, id, x, y, w, h, score, cls, vis)."""
    raise NotImplementedError


def read_mot_results(filepath: Path) -> list[dict]:
    """Read MOTChallenge format results file."""
    raise NotImplementedError
