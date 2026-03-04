"""Export predictions to MOTChallenge format."""

from __future__ import annotations

import csv
from pathlib import Path


def write_mot_results(predictions: list[dict], output_path: Path) -> None:
    """Write predictions in MOTChallenge format.

    Each prediction dict: {frame_id, track_id, bbox: [x,y,w,h], score, class_id}
    Output: frame, id, x, y, w, h, score, class, visibility
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for pred in sorted(predictions, key=lambda p: (p["frame_id"], p["track_id"])):
        x, y, w, h = pred["bbox"]
        line = (
            f"{pred['frame_id']},{pred['track_id']},"
            f"{x:.2f},{y:.2f},{w:.2f},{h:.2f},"
            f"{pred.get('score', 1.0):.4f},"
            f"{pred.get('class_id', -1)},-1\n"
        )
        lines.append(line)
    with open(output_path, "w") as f:
        f.writelines(lines)


def read_mot_results(filepath: Path) -> list[dict]:
    """Read MOTChallenge format results file."""
    results = []
    if not filepath.exists():
        return results
    with open(filepath) as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 6:
                continue
            row = [x.strip() for x in row]
            results.append({
                "frame_id": int(row[0]),
                "track_id": int(row[1]),
                "bbox": [float(row[2]), float(row[3]), float(row[4]), float(row[5])],
                "score": float(row[6]) if len(row) > 6 else 1.0,
                "class_id": int(row[7]) if len(row) > 7 else -1,
            })
    return results
