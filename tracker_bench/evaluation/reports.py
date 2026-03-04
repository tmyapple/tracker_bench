"""Report generation: CSV, JSON, Markdown."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from tracker_bench.evaluation.results_schema import ResultsBundle


def generate_csv(results: ResultsBundle, output_path: Path) -> None:
    """Generate CSV summary report."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = _build_summary_rows(results)
    if not rows:
        return

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def generate_json(results: ResultsBundle, output_path: Path) -> None:
    """Generate JSON results file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data = results.model_dump(mode="json")
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2, default=str)


def generate_markdown(
    results: ResultsBundle, output_path: Path, metrics: str = "all"
) -> None:
    """Generate Markdown leaderboard table."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    lines.append(f"# Benchmark Results: {results.tracker_meta.name}\n")
    lines.append(f"Dataset: {results.dataset_meta.name} ({results.dataset_meta.split})\n")
    lines.append(f"Sequences: {len(results.dataset_meta.sequences)}, "
                 f"Tracklets: {results.dataset_meta.num_tracklets}\n")
    lines.append("")

    # SOT metrics table
    if results.sot_metrics and metrics in ("all", "sot"):
        m = results.sot_metrics
        lines.append("## SOT Metrics\n")
        lines.append("| Metric | Value |")
        lines.append("|--------|-------|")
        lines.append(f"| Mean IoU | {m.mean_iou:.4f} |")
        lines.append(f"| Success AUC | {m.success_auc:.4f} |")
        lines.append(f"| Success@0.5 | {m.success_at_50:.4f} |")
        lines.append(f"| Success@0.75 | {m.success_at_75:.4f} |")
        lines.append(f"| Precision@20px | {m.precision_at_20:.4f} |")
        lines.append(f"| Precision@10px | {m.precision_at_10:.4f} |")
        lines.append(f"| Failures | {m.failure_count} |")
        lines.append(f"| FPS | {m.fps:.1f} |")
        lines.append(f"| Latency Mean | {m.latency_mean_ms:.2f} ms |")
        lines.append(f"| Latency P50 | {m.latency_p50_ms:.2f} ms |")
        lines.append(f"| Latency P95 | {m.latency_p95_ms:.2f} ms |")
        lines.append("")

    # Consistency metrics table
    if results.consistency_metrics and metrics in ("all", "consistency"):
        c = results.consistency_metrics
        lines.append("## Consistency Metrics\n")
        lines.append("| Metric | Value |")
        lines.append("|--------|-------|")
        lines.append(f"| IDF1 | {c.idf1:.4f} |")
        lines.append(f"| ID Switches | {c.id_switches} |")
        lines.append(f"| Fragmentation | {c.fragmentation} |")
        lines.append(f"| Track Continuity | {c.track_continuity_score:.4f} |")
        lines.append("")

    # MOT metrics table
    if results.mot_metrics and metrics in ("all", "mot"):
        m = results.mot_metrics
        lines.append("## MOT Metrics\n")
        lines.append("| Metric | Value |")
        lines.append("|--------|-------|")
        lines.append(f"| HOTA | {m.hota:.4f} |")
        lines.append(f"| IDF1 | {m.idf1:.4f} |")
        lines.append(f"| MOTA | {m.mota:.4f} |")
        lines.append(f"| MOTP | {m.motp:.4f} |")
        lines.append(f"| DetA | {m.det_a:.4f} |")
        lines.append(f"| AssA | {m.ass_a:.4f} |")
        lines.append(f"| FP | {m.fp} |")
        lines.append(f"| FN | {m.fn} |")
        lines.append(f"| ID Switches | {m.id_switches} |")
        lines.append("")

    with open(output_path, "w") as f:
        f.write("\n".join(lines))


def generate_per_sequence_csv(results: ResultsBundle, output_path: Path) -> None:
    """Generate per-sequence CSV report."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    from tracker_bench.evaluation.sot_metrics import compute_sot_metrics

    rows = []
    # Group tracklets by sequence
    seq_tracklets: dict[str, list] = {}
    for tr in results.tracklet_results:
        seq_tracklets.setdefault(tr.sequence_id, []).append(tr)

    for seq_id, tracklets in sorted(seq_tracklets.items()):
        all_frames = []
        for tr in tracklets:
            all_frames.extend(tr.frames)

        if all_frames:
            metrics = compute_sot_metrics(all_frames)
            row = {"sequence": seq_id, "num_tracklets": len(tracklets)}
            row.update({k: v for k, v in metrics.items()
                        if not isinstance(v, list)})
            rows.append(row)

    if not rows:
        return

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def _build_summary_rows(results: ResultsBundle) -> list[dict]:
    """Build summary rows for CSV output."""
    row: dict = {
        "tracker": results.tracker_meta.name,
        "dataset": results.dataset_meta.name,
        "split": results.dataset_meta.split,
        "num_sequences": len(results.dataset_meta.sequences),
        "num_tracklets": results.dataset_meta.num_tracklets,
    }

    if results.sot_metrics:
        m = results.sot_metrics
        row.update({
            "mean_iou": m.mean_iou,
            "success_auc": m.success_auc,
            "success_at_50": m.success_at_50,
            "success_at_75": m.success_at_75,
            "precision_at_20": m.precision_at_20,
            "precision_at_10": m.precision_at_10,
            "failure_count": m.failure_count,
            "fps": m.fps,
            "latency_mean_ms": m.latency_mean_ms,
            "latency_p50_ms": m.latency_p50_ms,
            "latency_p95_ms": m.latency_p95_ms,
        })

    if results.consistency_metrics:
        c = results.consistency_metrics
        row.update({
            "idf1": c.idf1,
            "id_switches": c.id_switches,
            "fragmentation": c.fragmentation,
            "track_continuity_score": c.track_continuity_score,
        })

    if results.mot_metrics:
        m = results.mot_metrics
        row.update({
            "hota": m.hota,
            "mot_idf1": m.idf1,
            "mota": m.mota,
            "motp": m.motp,
            "det_a": m.det_a,
            "ass_a": m.ass_a,
            "fp": m.fp,
            "fn": m.fn,
            "mot_id_switches": m.id_switches,
        })

    return [row]
