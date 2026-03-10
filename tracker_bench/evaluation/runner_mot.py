"""MOT evaluation runner."""

from __future__ import annotations

import logging

from tqdm import tqdm

from tracker_bench.config.schema import BenchConfig
from tracker_bench.datasets.registry import DatasetRegistry
from tracker_bench.evaluation.results_schema import (
    DatasetMeta,
    ResultsBundle,
    RunMeta,
    TrackerMeta,
)
from tracker_bench.trackers.base_mot import BaseMultiObjectTracker
from tracker_bench.trackers.registry import TrackerRegistry

logger = logging.getLogger(__name__)


class MOTRunner:
    """Run MOT evaluation loop."""

    def __init__(self, config: BenchConfig) -> None:
        self.config = config

    def run(self) -> ResultsBundle:
        """Run full MOT evaluation and return results."""
        cfg = self.config

        dataset_cls = DatasetRegistry.get(cfg.dataset.name)
        dataset = dataset_cls(root=cfg.dataset.root, split=cfg.dataset.split)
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

        tracker_names = cfg.tracker.names
        all_predictions: dict[str, list[dict]] = {}
        seq_ids_used = []

        for tracker_name in tracker_names:
            tracker_cls = TrackerRegistry.get(tracker_name)

            for seq in tqdm(sequences, desc=f"[{tracker_name}] Sequences"):
                seq_ids_used.append(seq.seq_id)
                tracker: BaseMultiObjectTracker = tracker_cls()
                tracker.initialize({
                    "img_width": seq.img_width,
                    "img_height": seq.img_height,
                    "fps": seq.fps,
                })

                preds = []
                for frame_id in range(1, seq.seq_length + 1):
                    frame = dataset.get_frame(seq.seq_id, frame_id)
                    tracks = tracker.update(frame)
                    for track in tracks:
                        preds.append({
                            "frame_id": frame_id,
                            "track_id": track.track_id,
                            "bbox": track.bbox,
                            "score": track.score,
                            "class_id": track.cls,
                        })

                tracker.finalize()
                all_predictions[seq.seq_id] = preds

        # Build results
        run_meta = RunMeta.auto_populate()
        tracker_meta = TrackerMeta(
            name=",".join(tracker_names),
            params=cfg.tracker.params,
        )
        dataset_meta = DatasetMeta(
            name=cfg.dataset.name,
            split=cfg.dataset.split,
            sequences=list(set(seq_ids_used)),
        )

        bundle = ResultsBundle(
            run_meta=run_meta,
            tracker_meta=tracker_meta,
            dataset_meta=dataset_meta,
        )

        return bundle
