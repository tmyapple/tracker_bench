"""TrackEval wrapper for MOT metric computation."""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def run_trackeval(gt_dir: Path, pred_dir: Path, sequences: list[str]) -> dict:
    """Run TrackEval and return parsed metrics.

    Args:
        gt_dir: Directory containing GT files in MOTChallenge format.
        pred_dir: Directory containing prediction files.
        sequences: List of sequence names to evaluate.

    Returns:
        Dict with keys: hota, idf1, mota, motp, det_a, ass_a, fp, fn, id_switches
    """
    try:
        import trackeval
    except ImportError:
        logger.error("trackeval not installed. Run: pip install trackeval")
        return {}

    eval_config = trackeval.Evaluator.get_default_eval_config()
    eval_config["USE_PARALLEL"] = False
    eval_config["PRINT_RESULTS"] = False
    eval_config["PRINT_CONFIG"] = False

    dataset_config = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    dataset_config["GT_FOLDER"] = str(gt_dir)
    dataset_config["TRACKERS_FOLDER"] = str(pred_dir.parent)
    dataset_config["TRACKERS_TO_EVAL"] = [pred_dir.name]
    dataset_config["SEQ_INFO"] = {seq: None for seq in sequences}
    dataset_config["CLASSES_TO_EVAL"] = ["pedestrian"]
    dataset_config["SKIP_SPLIT_FOL"] = True

    evaluator = trackeval.Evaluator(eval_config)
    dataset_list = [trackeval.datasets.MotChallenge2DBox(dataset_config)]
    metrics_list = [
        trackeval.metrics.HOTA(),
        trackeval.metrics.CLEAR(),
        trackeval.metrics.Identity(),
    ]

    try:
        output_res, _ = evaluator.evaluate(dataset_list, metrics_list)
    except Exception as e:
        logger.error("TrackEval failed: %s", e)
        return {}

    # Parse results
    result = {
        "hota": 0.0, "idf1": 0.0, "mota": 0.0, "motp": 0.0,
        "det_a": 0.0, "ass_a": 0.0, "fp": 0, "fn": 0, "id_switches": 0,
    }

    try:
        tracker_name = pred_dir.name
        tracker_res = output_res["MotChallenge2DBox"][tracker_name]
        combined = tracker_res.get("COMBINED_SEQ", {}).get("pedestrian", {})

        if "HOTA" in combined:
            hota_data = combined["HOTA"]
            result["hota"] = float(hota_data.get("HOTA", [0])[0]) if isinstance(hota_data.get("HOTA"), list) else float(hota_data.get("HOTA", 0))
            result["det_a"] = float(hota_data.get("DetA", [0])[0]) if isinstance(hota_data.get("DetA"), list) else float(hota_data.get("DetA", 0))
            result["ass_a"] = float(hota_data.get("AssA", [0])[0]) if isinstance(hota_data.get("AssA"), list) else float(hota_data.get("AssA", 0))

        if "CLEAR" in combined:
            clear_data = combined["CLEAR"]
            result["mota"] = float(clear_data.get("MOTA", 0))
            result["motp"] = float(clear_data.get("MOTP", 0))
            result["fp"] = int(clear_data.get("CLR_FP", 0))
            result["fn"] = int(clear_data.get("CLR_FN", 0))
            result["id_switches"] = int(clear_data.get("IDSW", 0))

        if "Identity" in combined:
            id_data = combined["Identity"]
            result["idf1"] = float(id_data.get("IDF1", 0))

    except (KeyError, IndexError, TypeError) as e:
        logger.warning("Failed to parse TrackEval results: %s", e)

    return result
