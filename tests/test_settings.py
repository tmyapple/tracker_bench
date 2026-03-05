"""Tests for settings and dataset root resolution."""

import json
import os
from pathlib import Path
from unittest import mock

from tracker_bench.config.settings import (
    DEFAULT_DATA_ROOT,
    ENV_VAR,
    _load_settings,
    _save_settings,
    resolve_data_root,
    save_data_root,
)


def test_resolve_default():
    """Without env var or saved settings, returns the default."""
    with mock.patch.dict(os.environ, {}, clear=True):
        with mock.patch("tracker_bench.config.settings.SETTINGS_FILE", Path("/nonexistent/file")):
            result = resolve_data_root()
    assert result == DEFAULT_DATA_ROOT


def test_resolve_env_var_highest_priority(tmp_path):
    """Env var takes priority over persisted settings."""
    # Save a setting
    settings_file = tmp_path / "settings.json"
    settings_file.write_text(json.dumps({"data_root": "/saved/path"}))

    env_path = "/env/var/path"
    with mock.patch.dict(os.environ, {ENV_VAR: env_path}):
        with mock.patch("tracker_bench.config.settings.SETTINGS_FILE", settings_file):
            result = resolve_data_root()
    assert result == Path(env_path)


def test_resolve_persisted_over_default(tmp_path):
    """Persisted setting takes priority over default."""
    settings_file = tmp_path / "settings.json"
    settings_file.write_text(json.dumps({"data_root": "/custom/data"}))

    with mock.patch.dict(os.environ, {}, clear=True):
        with mock.patch("tracker_bench.config.settings.SETTINGS_FILE", settings_file):
            result = resolve_data_root()
    assert result == Path("/custom/data")


def test_save_and_load_data_root(tmp_path):
    """save_data_root persists and _load_settings reads it back."""
    settings_file = tmp_path / "sub" / "settings.json"
    settings_dir = tmp_path / "sub"

    with mock.patch("tracker_bench.config.settings.SETTINGS_FILE", settings_file):
        with mock.patch("tracker_bench.config.settings.SETTINGS_DIR", settings_dir):
            save_data_root(Path("/my/dataset"))

    data = json.loads(settings_file.read_text())
    assert data["data_root"] == "/my/dataset"

    with mock.patch("tracker_bench.config.settings.SETTINGS_FILE", settings_file):
        loaded = _load_settings()
    assert loaded["data_root"] == "/my/dataset"


def test_save_preserves_other_keys(tmp_path):
    """save_data_root doesn't clobber unrelated settings."""
    settings_file = tmp_path / "settings.json"
    settings_file.write_text(json.dumps({"other_key": "value"}))

    with mock.patch("tracker_bench.config.settings.SETTINGS_FILE", settings_file):
        with mock.patch("tracker_bench.config.settings.SETTINGS_DIR", tmp_path):
            save_data_root(Path("/new/root"))

    data = json.loads(settings_file.read_text())
    assert data["other_key"] == "value"
    assert data["data_root"] == "/new/root"


def test_corrupted_settings_file_falls_back(tmp_path):
    """Corrupted settings file falls through to default."""
    settings_file = tmp_path / "settings.json"
    settings_file.write_text("not valid json{{{")

    with mock.patch.dict(os.environ, {}, clear=True):
        with mock.patch("tracker_bench.config.settings.SETTINGS_FILE", settings_file):
            result = resolve_data_root()
    assert result == DEFAULT_DATA_ROOT


def test_bench_config_uses_resolved_root():
    """BenchConfig default root comes from resolve_data_root."""
    with mock.patch.dict(os.environ, {ENV_VAR: "/from/env"}):
        from tracker_bench.config.schema import DatasetConfig
        cfg = DatasetConfig()
    assert cfg.root == Path("/from/env")
