"""Pydantic models for evaluation results."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class RunMeta(BaseModel):
    """Metadata about a benchmark run."""
    timestamp: str = ""
    platform: str = ""
    python_version: str = ""
    opencv_version: str = ""
    config_hash: str = ""
    git_commit: str = ""

    @classmethod
    def auto_populate(cls) -> RunMeta:
        """Create RunMeta with auto-detected system info."""
        import datetime
        import hashlib
        import platform
        import sys

        try:
            import cv2
            opencv_ver = cv2.__version__
        except ImportError:
            opencv_ver = "unknown"

        return cls(
            timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            platform=platform.platform(),
            python_version=sys.version.split()[0],
            opencv_version=opencv_ver,
        )


class TrackerMeta(BaseModel):
    """Metadata about the tracker."""
    name: str
    params: dict = Field(default_factory=dict)


class DatasetMeta(BaseModel):
    """Metadata about the dataset."""
    name: str
    split: str = "train"
    sequences: list[str] = Field(default_factory=list)
    num_tracklets: int = 0


class FrameResult(BaseModel):
    """Per-frame tracking result."""
    frame_id: int
    bbox: list[float] = Field(default_factory=list)  # [x, y, w, h]
    gt_bbox: list[float] = Field(default_factory=list)
    ok: bool = False
    iou: float = 0.0
    center_error: float = 0.0
    elapsed_ms: float = 0.0


class SOTMetrics(BaseModel):
    """SOT evaluation metrics."""
    mean_iou: float = 0.0
    success_auc: float = 0.0
    success_at_50: float = 0.0
    success_at_75: float = 0.0
    precision_at_20: float = 0.0
    precision_at_10: float = 0.0
    failure_count: int = 0
    fps: float = 0.0
    latency_mean_ms: float = 0.0
    latency_p50_ms: float = 0.0
    latency_p95_ms: float = 0.0
    success_curve: list[float] = Field(default_factory=list)
    precision_curve: list[float] = Field(default_factory=list)


class TrackletResult(BaseModel):
    """Per-tracklet tracking result."""
    track_id: int
    sequence_id: str
    frames: list[FrameResult] = Field(default_factory=list)
    metrics: Optional[SOTMetrics] = None


class ConsistencyMetrics(BaseModel):
    """SOT consistency metrics (via motmetrics)."""
    idf1: float = 0.0
    id_switches: int = 0
    fragmentation: int = 0
    track_continuity_score: float = 0.0


class MOTMetrics(BaseModel):
    """MOT evaluation metrics (via TrackEval)."""
    hota: float = 0.0
    idf1: float = 0.0
    mota: float = 0.0
    motp: float = 0.0
    det_a: float = 0.0
    ass_a: float = 0.0
    fp: int = 0
    fn: int = 0
    id_switches: int = 0


class ResultsBundle(BaseModel):
    """Complete results from a benchmark run."""
    run_meta: RunMeta = Field(default_factory=RunMeta)
    tracker_meta: TrackerMeta
    dataset_meta: DatasetMeta
    tracklet_results: list[TrackletResult] = Field(default_factory=list)
    sot_metrics: Optional[SOTMetrics] = None
    consistency_metrics: Optional[ConsistencyMetrics] = None
    mot_metrics: Optional[MOTMetrics] = None
