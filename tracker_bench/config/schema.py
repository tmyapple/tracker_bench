"""Pydantic config models for tracker-bench."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from tracker_bench.config.settings import resolve_data_root


class DatasetConfig(BaseModel):
    """Dataset configuration."""
    model_config = {"extra": "forbid"}

    name: str = "mot17"
    root: Path = Field(default_factory=resolve_data_root)
    split: str = "train"
    sequences: list[str] = Field(default_factory=list)
    det_type: Optional[str] = None
    min_tracklet_length: int = 60
    min_visibility: float = 0.5


class TrackerConfig(BaseModel):
    """Tracker configuration."""
    model_config = {"extra": "forbid"}

    names: list[str] = Field(default_factory=lambda: ["csrt"])
    params: dict[str, dict] = Field(default_factory=dict)


class DetectorConfig(BaseModel):
    """Detector configuration."""
    model_config = {"extra": "forbid", "protected_namespaces": ()}

    name: str = "yolov8"
    model_path: Optional[Path] = None
    confidence: float = 0.5
    nms_threshold: float = 0.45
    classes: list[int] = Field(default_factory=lambda: [0])
    device: str = "cpu"


class DebugConfig(BaseModel):
    """Debug/interactive mode configuration."""
    model_config = {"extra": "forbid"}

    enabled: bool = False
    display: bool = True
    record_video: bool = False
    output_dir: Path = Path("outputs/debug")
    roi: Optional[list[float]] = None


class OutputConfig(BaseModel):
    """Output configuration."""
    model_config = {"extra": "forbid"}

    dir: Path = Path("outputs")
    formats: list[str] = Field(default_factory=lambda: ["csv", "json", "markdown"])
    plots: bool = True
    metrics: str = "all"


class BenchConfig(BaseModel):
    """Top-level benchmark configuration."""
    model_config = {"extra": "forbid"}

    mode: str = "sot"
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    tracker: TrackerConfig = Field(default_factory=TrackerConfig)
    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    debug: DebugConfig = Field(default_factory=DebugConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)


def load_config(path: Path) -> BenchConfig:
    """Load and validate config from YAML file."""
    import yaml
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    return BenchConfig(**data)


def merge_configs(base: BenchConfig, override: dict) -> BenchConfig:
    """Merge a base config with override values."""
    base_dict = base.model_dump()
    _deep_merge(base_dict, override)
    return BenchConfig(**base_dict)


def _deep_merge(base: dict, override: dict) -> None:
    """Recursively merge override into base dict."""
    for key, value in override.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
