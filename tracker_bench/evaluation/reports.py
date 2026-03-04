"""Report generation: CSV, JSON, Markdown."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tracker_bench.evaluation.results_schema import ResultsBundle


def generate_csv(results: ResultsBundle, output_path: Path) -> None:
    """Generate CSV summary report."""
    raise NotImplementedError


def generate_json(results: ResultsBundle, output_path: Path) -> None:
    """Generate JSON results file."""
    raise NotImplementedError


def generate_markdown(results: ResultsBundle, output_path: Path, metrics: str = "all") -> None:
    """Generate Markdown leaderboard table."""
    raise NotImplementedError


def generate_per_sequence_csv(results: ResultsBundle, output_path: Path) -> None:
    """Generate per-sequence CSV report."""
    raise NotImplementedError
