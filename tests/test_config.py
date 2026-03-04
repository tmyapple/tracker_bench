"""Tests for config system."""

from pathlib import Path

import pytest
import yaml

from tracker_bench.config.schema import (
    BenchConfig,
    DatasetConfig,
    TrackerConfig,
    load_config,
    merge_configs,
)


def test_bench_config_defaults():
    """BenchConfig creates with all defaults."""
    config = BenchConfig()
    assert config.mode == "sot"
    assert config.dataset.name == "mot17"
    assert config.tracker.names == ["csrt"]


def test_strict_rejects_extras():
    """Strict mode rejects unknown keys."""
    with pytest.raises(Exception):
        BenchConfig(unknown_key="bad")


def test_dataset_config_strict():
    """DatasetConfig rejects unknown keys."""
    with pytest.raises(Exception):
        DatasetConfig(fake_field=True)


def test_load_yaml_default(tmp_path):
    """Load default.yaml preset."""
    config = load_config(Path("tracker_bench/config/default.yaml"))
    assert config.mode == "sot"
    assert "csv" in config.output.formats


def test_load_yaml_sot_preset():
    """Load mot17_sot.yaml preset."""
    config = load_config(Path("tracker_bench/config/mot17_sot.yaml"))
    assert config.mode == "sot"
    assert "csrt" in config.tracker.names
    assert "mosse" in config.tracker.names


def test_load_yaml_mot_preset():
    """Load mot17_mot.yaml preset."""
    config = load_config(Path("tracker_bench/config/mot17_mot.yaml"))
    assert config.mode == "mot"


def test_merge_configs_override():
    """merge_configs applies overrides correctly."""
    base = BenchConfig()
    result = merge_configs(base, {"mode": "mot", "tracker": {"names": ["kcf"]}})
    assert result.mode == "mot"
    assert result.tracker.names == ["kcf"]
    # Non-overridden fields preserved
    assert result.dataset.name == "mot17"


def test_merge_configs_deep_nested():
    """merge_configs does deep merge on nested dicts."""
    base = BenchConfig()
    result = merge_configs(base, {"dataset": {"split": "test"}})
    assert result.dataset.split == "test"
    assert result.dataset.name == "mot17"  # preserved


def test_custom_yaml(tmp_path):
    """Write and load a custom YAML config."""
    data = {
        "mode": "sot",
        "dataset": {"name": "mot17", "split": "train", "sequences": ["MOT17-02"]},
        "tracker": {"names": ["csrt"], "params": {}},
    }
    cfg_file = tmp_path / "custom.yaml"
    with open(cfg_file, "w") as f:
        yaml.dump(data, f)
    config = load_config(cfg_file)
    assert config.dataset.sequences == ["MOT17-02"]
