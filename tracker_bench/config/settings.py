"""Persistent user settings and dataset root resolution.

Priority order for dataset root:
  1. TRACKER_BENCH_DATA_ROOT environment variable
  2. Persisted setting in ~/.config/tracker_bench/settings.json
  3. Default: ~/.cache/tracker_bench/mot17
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

SETTINGS_DIR = Path("~/.config/tracker_bench").expanduser()
SETTINGS_FILE = SETTINGS_DIR / "settings.json"
ENV_VAR = "TRACKER_BENCH_DATA_ROOT"
DEFAULT_DATA_ROOT = Path("~/.cache/tracker_bench/mot17").expanduser()


def _load_settings() -> dict:
    """Load persisted settings from disk."""
    if SETTINGS_FILE.exists():
        try:
            with open(SETTINGS_FILE) as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            logger.warning("Failed to read settings file: %s", e)
    return {}


def _save_settings(data: dict) -> None:
    """Save settings to disk."""
    SETTINGS_DIR.mkdir(parents=True, exist_ok=True)
    with open(SETTINGS_FILE, "w") as f:
        json.dump(data, f, indent=2)


def resolve_data_root() -> Path:
    """Resolve the dataset root directory.

    Priority: env var > persisted setting > default.
    """
    # 1. Environment variable (highest priority)
    env_val = os.environ.get(ENV_VAR)
    if env_val:
        return Path(env_val).expanduser()

    # 2. Persisted settings
    settings = _load_settings()
    saved_root = settings.get("data_root")
    if saved_root:
        return Path(saved_root).expanduser()

    # 3. Default
    return DEFAULT_DATA_ROOT


def save_data_root(path: Path) -> None:
    """Persist the dataset root for future commands."""
    settings = _load_settings()
    settings["data_root"] = str(path)
    _save_settings(settings)
    logger.info("Saved dataset root to settings: %s", path)
