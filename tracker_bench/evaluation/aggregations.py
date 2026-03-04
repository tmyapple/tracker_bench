"""Metric aggregation across tracklets, sequences, and datasets."""

from __future__ import annotations

import numpy as np

from tracker_bench.evaluation.sot_metrics import compute_sot_metrics


def aggregate_tracklet_metrics(frame_results: list) -> dict:
    """Aggregate per-frame metrics into per-tracklet metrics."""
    return compute_sot_metrics(frame_results)


def aggregate_sequence_metrics(tracklet_metrics: list[dict]) -> dict:
    """Aggregate per-tracklet metrics into per-sequence metrics (weighted by frame count)."""
    return _weighted_mean(tracklet_metrics)


def aggregate_dataset_metrics(sequence_metrics: list[dict]) -> dict:
    """Aggregate per-sequence metrics into dataset-level metrics."""
    return _weighted_mean(sequence_metrics)


def aggregate_global_metrics(dataset_metrics: list[dict]) -> dict:
    """Aggregate across datasets into global metrics."""
    return _weighted_mean(dataset_metrics)


def _weighted_mean(metrics_list: list[dict]) -> dict:
    """Compute weighted mean of metric dicts. Weight by 'num_frames' if present."""
    if not metrics_list:
        return {}

    # Collect all numeric keys
    numeric_keys = set()
    list_keys = set()
    int_keys = {"failure_count", "num_frames"}

    for m in metrics_list:
        for k, v in m.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                numeric_keys.add(k)
            elif isinstance(v, list):
                list_keys.add(k)

    weights = []
    for m in metrics_list:
        w = m.get("num_frames", 1)
        weights.append(w if w > 0 else 1)

    total_weight = sum(weights)
    if total_weight == 0:
        total_weight = 1

    result: dict = {}

    # Weighted mean for numeric keys
    for k in numeric_keys:
        values = []
        ws = []
        for m, w in zip(metrics_list, weights):
            v = m.get(k)
            if v is not None and np.isfinite(v):
                values.append(v)
                ws.append(w)
        if values:
            total_w = sum(ws)
            if total_w > 0:
                val = sum(v * w for v, w in zip(values, ws)) / total_w
            else:
                val = np.mean(values)
            if k in int_keys:
                result[k] = int(round(val))
            else:
                result[k] = float(val)
        else:
            result[k] = 0.0 if k not in int_keys else 0

    # Element-wise weighted mean for list keys (success_curve, precision_curve)
    for k in list_keys:
        arrays = []
        ws = []
        for m, w in zip(metrics_list, weights):
            v = m.get(k)
            if v and isinstance(v, list) and len(v) > 0:
                arrays.append(np.array(v))
                ws.append(w)
        if arrays:
            max_len = max(len(a) for a in arrays)
            # Pad shorter arrays
            padded = []
            for a in arrays:
                if len(a) < max_len:
                    a = np.pad(a, (0, max_len - len(a)), constant_values=0)
                padded.append(a)

            total_w = sum(ws)
            if total_w > 0:
                weighted = sum(a * w for a, w in zip(padded, ws)) / total_w
            else:
                weighted = np.mean(padded, axis=0)
            result[k] = weighted.tolist()
        else:
            result[k] = []

    return result
