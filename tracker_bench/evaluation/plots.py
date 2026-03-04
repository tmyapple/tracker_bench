"""Matplotlib plots for success and precision curves."""

from __future__ import annotations

from pathlib import Path


def plot_success_curve(curves: dict[str, list[float]], output_path: Path) -> None:
    """Plot success curves for one or more trackers."""
    raise NotImplementedError


def plot_precision_curve(curves: dict[str, list[float]], output_path: Path) -> None:
    """Plot precision curves for one or more trackers."""
    raise NotImplementedError
