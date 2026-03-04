"""MOT17 dataset downloader with checksum verification."""

from __future__ import annotations

import hashlib
import logging
import shutil
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

logger = logging.getLogger(__name__)


class MOT17Downloader:
    """Download and extract MOT17 dataset."""

    MOT17_URL = "https://motchallenge.net/data/MOT17.zip"
    SHA256 = ""  # Will be populated if official hash is known

    def __init__(self, cache_dir: Path | None = None) -> None:
        self.cache_dir = cache_dir or Path("~/.cache/tracker_bench").expanduser()

    def download(self, dest: Path | None = None) -> Path:
        """Download MOT17 dataset."""
        dest = dest or self.cache_dir / "mot17"
        if dest.exists() and any(dest.iterdir()):
            logger.info("Dataset already exists at %s", dest)
            return dest

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        archive_path = self.cache_dir / "MOT17.zip"

        if not archive_path.exists():
            logger.info("Downloading MOT17 from %s", self.MOT17_URL)
            try:
                response = requests.get(self.MOT17_URL, stream=True, timeout=30)
                response.raise_for_status()
                total = int(response.headers.get("content-length", 0))

                with open(archive_path, "wb") as f:
                    with tqdm(total=total, unit="B", unit_scale=True, desc="MOT17") as pbar:
                        for chunk in response.iter_content(chunk_size=8192):
                            f.write(chunk)
                            pbar.update(len(chunk))
            except (requests.RequestException, OSError) as e:
                logger.error("Download failed: %s", e)
                if archive_path.exists():
                    archive_path.unlink()
                print("\nAutomatic download failed. Please download MOT17 manually:")
                print(f"  URL: {self.MOT17_URL}")
                print(f"  Extract to: {dest}")
                raise

        if self.SHA256 and not self.verify_checksum(archive_path):
            logger.error("Checksum verification failed")
            archive_path.unlink()
            raise ValueError("SHA256 checksum mismatch for MOT17.zip")

        return self.extract(archive_path, dest)

    def verify_checksum(self, filepath: Path) -> bool:
        """Verify SHA256 checksum of downloaded file."""
        if not self.SHA256:
            return True

        sha256 = hashlib.sha256()
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha256.update(chunk)

        return sha256.hexdigest() == self.SHA256

    def extract(self, archive: Path, dest: Path) -> Path:
        """Extract downloaded archive."""
        logger.info("Extracting %s to %s", archive, dest)
        dest.mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(archive, "r") as zf:
            zf.extractall(dest)

        # MOT17.zip often extracts to a MOT17/ subdirectory
        mot17_subdir = dest / "MOT17"
        if mot17_subdir.exists() and mot17_subdir.is_dir():
            # Move contents up
            for item in mot17_subdir.iterdir():
                target = dest / item.name
                if not target.exists():
                    shutil.move(str(item), str(target))
            mot17_subdir.rmdir()

        logger.info("Extraction complete: %s", dest)
        return dest

    def validate_structure(self, root: Path) -> bool:
        """Validate expected dataset directory structure."""
        train_dir = root / "train"
        if not train_dir.exists():
            # Maybe sequences are directly in root
            has_seqs = any(
                (d / "img1").exists() for d in root.iterdir() if d.is_dir()
            )
            return has_seqs
        return train_dir.exists() and any(train_dir.iterdir())
