"""Metric aggregation across tracklets, sequences, and datasets."""

from __future__ import annotations


def aggregate_tracklet_metrics(frame_results: list) -> dict:
    """Aggregate per-frame metrics into per-tracklet metrics."""
    raise NotImplementedError


def aggregate_sequence_metrics(tracklet_metrics: list[dict]) -> dict:
    """Aggregate per-tracklet metrics into per-sequence metrics (weighted by frame count)."""
    raise NotImplementedError


def aggregate_dataset_metrics(sequence_metrics: list[dict]) -> dict:
    """Aggregate per-sequence metrics into dataset-level metrics."""
    raise NotImplementedError


def aggregate_global_metrics(dataset_metrics: list[dict]) -> dict:
    """Aggregate across datasets into global metrics."""
    raise NotImplementedError
