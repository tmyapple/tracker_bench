"""Dataset registry for pluggable dataset support."""

from __future__ import annotations

from typing import Any


class DatasetRegistry:
    """Registry for dataset plugins."""

    _datasets: dict[str, type] = {}

    @classmethod
    def register(cls, name: str, dataset_cls: type) -> None:
        """Register a dataset class by name."""
        cls._datasets[name] = dataset_cls

    @classmethod
    def get(cls, name: str) -> type:
        """Get a dataset class by name."""
        if name not in cls._datasets:
            raise KeyError(f"Unknown dataset: {name}. Available: {list(cls._datasets.keys())}")
        return cls._datasets[name]

    @classmethod
    def list(cls) -> list[str]:
        """List registered dataset names."""
        return list(cls._datasets.keys())


# Register built-in datasets
from tracker_bench.datasets.motchallenge import MOTChallengeDataset
DatasetRegistry.register("mot17", MOTChallengeDataset)
