"""SOT evaluation runner."""

from __future__ import annotations

import logging
import time

from tqdm import tqdm

from tracker_bench.config.schema import BenchConfig
from tracker_bench.datasets.registry import DatasetRegistry
from tracker_bench.evaluation.results_schema import (
    DatasetMeta,
    FrameResult,
    ResultsBundle,
    RunMeta,
    SOTMetrics,
    TrackerMeta,
    TrackletResult,
)
from tracker_bench.evaluation.sot_metrics import center_error, compute_iou
from tracker_bench.trackers.base_sot import BaseSingleObjectTracker
from tracker_bench.trackers.registry import TrackerRegistry

logger = logging.getLogger(__name__)


class SOTRunner:
    """Run SOT evaluation loop."""

    def __init__(self, config: BenchConfig) -> None:
        self.config = config

    def run(self) -> ResultsBundle:
        """Run full SOT evaluation and return results."""
        cfg = self.config

        # Load dataset
        dataset_cls = DatasetRegistry.get(cfg.dataset.name)
        dataset = dataset_cls(root=cfg.dataset.root, split=cfg.dataset.split)

        # Get sequences
        sequences = dataset.list_sequences()
        if cfg.dataset.sequences:
            seq_set = set(cfg.dataset.sequences)
            sequences = [
                s for s in sequences
                if s.seq_id in seq_set
                or any(s.seq_id.startswith(prefix + "-") for prefix in seq_set)
            ]
        if cfg.dataset.det_type:
            sequences = [
                s for s in sequences
                if s.seq_id.endswith(f"-{cfg.dataset.det_type}")
            ]

        if not sequences:
            logger.warning("No sequences found")

        tracker_names = cfg.tracker.names
        all_tracklet_results: list[TrackletResult] = []
        seq_ids_used: list[str] = []
        total_tracklets = 0

        for tracker_name in tracker_names:
            tracker_cls = TrackerRegistry.get(tracker_name)

            for seq in tqdm(sequences, desc=f"[{tracker_name}] Sequences"):
                seq_ids_used.append(seq.seq_id)
                tracklets = dataset.get_tracklets(
                    seq.seq_id,
                    min_length=cfg.dataset.min_tracklet_length,
                    min_visibility=cfg.dataset.min_visibility,
                )

                for tracklet in tqdm(
                    tracklets, desc=f"  Tracklets in {seq.seq_id}", leave=False
                ):
                    tracker = tracker_cls()
                    frame_results = self.run_tracklet(tracker, tracklet, dataset)
                    total_tracklets += 1

                    all_tracklet_results.append(TrackletResult(
                        track_id=tracklet.track_id,
                        sequence_id=seq.seq_id,
                        frames=frame_results,
                    ))

        # Compute aggregate SOT metrics across all tracklets
        all_frames = []
        for tr in all_tracklet_results:
            all_frames.extend(tr.frames)

        sot_metrics = None
        if all_frames:
            from tracker_bench.evaluation.sot_metrics import compute_sot_metrics
            metrics_dict = compute_sot_metrics(all_frames)
            sot_metrics = SOTMetrics(**metrics_dict)

        # Build results bundle
        run_meta = RunMeta.auto_populate()
        tracker_meta = TrackerMeta(
            name=",".join(tracker_names),
            params=cfg.tracker.params,
        )
        dataset_meta = DatasetMeta(
            name=cfg.dataset.name,
            split=cfg.dataset.split,
            sequences=list(set(seq_ids_used)),
            num_tracklets=total_tracklets,
        )

        bundle = ResultsBundle(
            run_meta=run_meta,
            tracker_meta=tracker_meta,
            dataset_meta=dataset_meta,
            tracklet_results=all_tracklet_results,
            sot_metrics=sot_metrics,
        )

        return bundle

    def run_tracklet(
        self,
        tracker: BaseSingleObjectTracker,
        tracklet,
        dataset,
    ) -> list[FrameResult]:
        """Run tracker on a single tracklet. Never stops early."""
        annotations = tracklet.annotations
        if not annotations:
            return []

        frame_results: list[FrameResult] = []

        # Initialize on first frame
        first_ann = annotations[0]
        frame = dataset.get_frame(tracklet.sequence_id, first_ann.frame_id)
        tracker.initialize(frame, first_ann.bbox)

        frame_results.append(FrameResult(
            frame_id=first_ann.frame_id,
            bbox=first_ann.bbox,
            gt_bbox=first_ann.bbox,
            ok=True,
            iou=1.0,
            center_error=0.0,
            elapsed_ms=0.0,
        ))

        # Track through remaining frames
        for ann in annotations[1:]:
            frame = dataset.get_frame(tracklet.sequence_id, ann.frame_id)

            t0 = time.perf_counter()
            ok, pred_bbox = tracker.update(frame)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            if ok:
                iou = compute_iou(pred_bbox, ann.bbox)
                ce = center_error(pred_bbox, ann.bbox)
            else:
                iou = 0.0
                ce = float("inf")
                pred_bbox = [0.0, 0.0, 0.0, 0.0]

            frame_results.append(FrameResult(
                frame_id=ann.frame_id,
                bbox=pred_bbox,
                gt_bbox=ann.bbox,
                ok=ok,
                iou=iou,
                center_error=ce,
                elapsed_ms=elapsed_ms,
            ))

        return frame_results
