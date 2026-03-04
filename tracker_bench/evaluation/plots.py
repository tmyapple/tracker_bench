"""Matplotlib plots for success and precision curves."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_success_curve(
    curves: dict[str, list[float]], output_path: Path
) -> None:
    """Plot success curves for one or more trackers.

    Args:
        curves: Dict mapping tracker name to success curve values.
        output_path: Path to save the PNG file.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    thresholds = np.arange(0, 1.05, 0.05)

    for name, curve in curves.items():
        curve_arr = np.array(curve)
        # Ensure same length as thresholds
        if len(curve_arr) != len(thresholds):
            x = np.linspace(0, 1, len(curve_arr))
            curve_arr = np.interp(thresholds, x, curve_arr)
        auc = float(np.mean(curve_arr))
        ax.plot(thresholds, curve_arr, label=f"{name} [AUC={auc:.3f}]", linewidth=2)

    ax.set_xlabel("Overlap Threshold", fontsize=12)
    ax.set_ylabel("Success Rate", fontsize=12)
    ax.set_title("Success Plot", fontsize=14)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="lower left", fontsize=10)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_precision_curve(
    curves: dict[str, list[float]], output_path: Path
) -> None:
    """Plot precision curves for one or more trackers.

    Args:
        curves: Dict mapping tracker name to precision curve values.
        output_path: Path to save the PNG file.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    thresholds = np.arange(0, 51, 1)

    for name, curve in curves.items():
        curve_arr = np.array(curve)
        if len(curve_arr) != len(thresholds):
            x = np.linspace(0, 50, len(curve_arr))
            curve_arr = np.interp(thresholds, x, curve_arr)
        p20 = float(curve_arr[20]) if len(curve_arr) > 20 else 0.0
        ax.plot(thresholds, curve_arr, label=f"{name} [P@20={p20:.3f}]", linewidth=2)

    ax.set_xlabel("Location Error Threshold (pixels)", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title("Precision Plot", fontsize=14)
    ax.set_xlim(0, 50)
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
