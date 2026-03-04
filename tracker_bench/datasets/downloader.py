"""MOT17 dataset downloader with checksum verification."""

from __future__ import annotations

from pathlib import Path


class MOT17Downloader:
    """Download and extract MOT17 dataset."""

    MOT17_URL = "https://motchallenge.net/data/MOT17.zip"
    SHA256 = ""  # To be filled with actual hash

    def __init__(self, cache_dir: Path | None = None) -> None:
        self.cache_dir = cache_dir or Path("~/.cache/tracker_bench").expanduser()

    def download(self, dest: Path | None = None) -> Path:
        """Download MOT17 dataset."""
        raise NotImplementedError

    def verify_checksum(self, filepath: Path) -> bool:
        """Verify SHA256 checksum of downloaded file."""
        raise NotImplementedError

    def extract(self, archive: Path, dest: Path) -> Path:
        """Extract downloaded archive."""
        raise NotImplementedError

    def validate_structure(self, root: Path) -> bool:
        """Validate expected dataset directory structure."""
        raise NotImplementedError
