"""Interactive debug mode with ROI selection and overlay."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import cv2

from tracker_bench.datasets.registry import DatasetRegistry
from tracker_bench.evaluation.sot_metrics import center_error, compute_iou
from tracker_bench.trackers.registry import TrackerRegistry

logger = logging.getLogger(__name__)


def parse_roi(roi_str: str | None = None, roi_file: str | None = None) -> list[float] | None:
    """Parse ROI from string or JSON file."""
    if roi_str:
        parts = [float(x.strip()) for x in roi_str.split(",")]
        if len(parts) == 4:
            return parts
        raise ValueError(f"ROI must be x,y,w,h but got {len(parts)} values")
    if roi_file:
        with open(roi_file) as f:
            data = json.load(f)
        if isinstance(data, list) and len(data) == 4:
            return [float(x) for x in data]
        if isinstance(data, dict) and all(k in data for k in ("x", "y", "w", "h")):
            return [float(data["x"]), float(data["y"]), float(data["w"]), float(data["h"])]
        raise ValueError("Invalid ROI file format")
    return None


def run_debug(
    sequence_id: str,
    tracker_name: str = "csrt",
    dataset_name: str = "mot17",
    roi_str: str | None = None,
    roi_file: str | None = None,
    record: bool = False,
    output_dir: str = "outputs/debug",
) -> None:
    """Run debug/interactive mode."""
    from tracker_bench.debug.recorder import DebugRecorder

    from tracker_bench.config.settings import resolve_data_root

    dataset_cls = DatasetRegistry.get(dataset_name)
    dataset = dataset_cls(root=resolve_data_root())
    seq_data = dataset.load_sequence(sequence_id)
    seq = seq_data.sequence

    tracker_cls = TrackerRegistry.get(tracker_name)
    tracker = tracker_cls()

    roi = parse_roi(roi_str, roi_file)

    # If no ROI provided, try GUI selection on first frame
    if roi is None:
        first_frame = dataset.get_frame(sequence_id, 1)
        try:
            x, y, w, h = cv2.selectROI("Select ROI", first_frame, fromCenter=False)
            cv2.destroyWindow("Select ROI")
            if w > 0 and h > 0:
                roi = [float(x), float(y), float(w), float(h)]
        except cv2.error:
            logger.warning("GUI not available. Use --roi x,y,w,h or --roi-file")
            return

    if roi is None:
        logger.error("No ROI specified")
        return

    out_path = Path(output_dir)
    recorder = DebugRecorder(out_path, record_video=record, fps=seq.fps,
                              frame_size=(seq.img_width, seq.img_height))

    # Initialize tracker
    first_frame = dataset.get_frame(sequence_id, 1)
    tracker.initialize(first_frame, roi)

    paused = False
    show_overlay = True
    failure_count = 0

    for frame_id in range(1, seq.seq_length + 1):
        frame = dataset.get_frame(sequence_id, frame_id)

        if frame_id == 1:
            pred_bbox = roi
            ok = True
            iou_val = 1.0
            ce_val = 0.0
        else:
            ok, pred_bbox = tracker.update(frame)
            # Get GT for this frame if available
            gt_anns = [a for a in seq_data.annotations if a.frame_id == frame_id]
            if gt_anns and ok:
                best_iou = max(compute_iou(pred_bbox, a.bbox) for a in gt_anns)
                iou_val = best_iou
                ce_val = min(center_error(pred_bbox, a.bbox) for a in gt_anns)
            else:
                iou_val = 0.0
                ce_val = float("inf")

        if not ok:
            failure_count += 1

        recorder.record_frame(frame_id, pred_bbox, ok, iou_val, ce_val)

        if show_overlay:
            display = frame.copy()
            if ok:
                x, y, w, h = [int(v) for v in pred_bbox]
                cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)
            # Stats overlay
            stats = f"Frame: {frame_id} | IoU: {iou_val:.3f} | Err: {ce_val:.1f} | Fails: {failure_count}"
            cv2.putText(display, stats, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            if record:
                recorder.write_video_frame(display)

            try:
                cv2.imshow("Debug", display)
                key = cv2.waitKey(1 if not paused else 0) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord(" "):
                    paused = not paused
                elif key == ord("n") and paused:
                    continue
                elif key == ord("o"):
                    show_overlay = not show_overlay
            except cv2.error:
                pass  # No display available (headless)

    recorder.finalize()
    try:
        cv2.destroyAllWindows()
    except cv2.error:
        pass
    logger.info("Debug session complete. Output: %s", out_path)
