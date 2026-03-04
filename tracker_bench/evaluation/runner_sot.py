"""SOT evaluation runner."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tracker_bench.config.schema import BenchConfig
    from tracker_bench.evaluation.results_schema import ResultsBundle


class SOTRunner:
    """Run SOT evaluation loop."""

    def __init__(self, config: BenchConfig) -> None:
        self.config = config

    def run(self) -> ResultsBundle:
        """Run full SOT evaluation and return results."""
        raise NotImplementedError

    def run_tracklet(self, tracker, tracklet, dataset) -> list:
        """Run tracker on a single tracklet."""
        raise NotImplementedError
