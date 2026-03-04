"""Cache management for downloaded datasets."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

logger = logging.getLogger(__name__)


class CacheManager:
    """Manage dataset cache directory."""

    DEFAULT_DIR = Path("~/.cache/tracker_bench").expanduser()

    def __init__(self, cache_dir: Path | None = None) -> None:
        self.cache_dir = cache_dir or self.DEFAULT_DIR

    def get_dataset_path(self, name: str) -> Path:
        """Get path for a cached dataset."""
        return self.cache_dir / name

    def is_cached(self, name: str) -> bool:
        """Check if dataset is cached."""
        path = self.get_dataset_path(name)
        return path.exists() and any(path.iterdir())

    def clear(self, name: str | None = None) -> None:
        """Clear cache for a dataset or all."""
        if name:
            path = self.get_dataset_path(name)
            if path.exists():
                shutil.rmtree(path)
                logger.info("Cleared cache for %s", name)
        else:
            if self.cache_dir.exists():
                shutil.rmtree(self.cache_dir)
                logger.info("Cleared all cache")

    def ensure_dir(self) -> Path:
        """Ensure cache directory exists."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        return self.cache_dir
