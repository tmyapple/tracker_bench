"""Cache management for downloaded datasets."""

from __future__ import annotations

from pathlib import Path


class CacheManager:
    """Manage dataset cache directory."""

    DEFAULT_DIR = Path("~/.cache/tracker_bench").expanduser()

    def __init__(self, cache_dir: Path | None = None) -> None:
        self.cache_dir = cache_dir or self.DEFAULT_DIR

    def get_dataset_path(self, name: str) -> Path:
        """Get path for a cached dataset."""
        raise NotImplementedError

    def is_cached(self, name: str) -> bool:
        """Check if dataset is cached."""
        raise NotImplementedError

    def clear(self, name: str | None = None) -> None:
        """Clear cache for a dataset or all."""
        raise NotImplementedError

    def ensure_dir(self) -> Path:
        """Ensure cache directory exists."""
        raise NotImplementedError
