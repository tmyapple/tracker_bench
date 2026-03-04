"""MOTChallenge dataset reader and GT parser."""

from __future__ import annotations

import configparser
import csv
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


@dataclass
class FrameAnnotation:
    """Single frame annotation from GT."""
    frame_id: int
    track_id: int
    bbox: list[float]  # [x, y, w, h]
    confidence: float = 1.0
    class_id: int = 1
    visibility: float = 1.0


@dataclass
class Tracklet:
    """Single identity tracklet extracted from GT."""
    track_id: int
    sequence_id: str
    annotations: list[FrameAnnotation] = field(default_factory=list)
    start_frame: int = 0
    end_frame: int = 0

    @property
    def length(self) -> int:
        return len(self.annotations)


@dataclass
class Sequence:
    """A single MOTChallenge sequence."""
    seq_id: str
    root: Path
    img_dir: Path
    gt_file: Path
    seq_length: int = 0
    img_width: int = 0
    img_height: int = 0
    fps: int = 30
    detector: str = ""


@dataclass
class SequenceData:
    """Loaded sequence with frames and annotations."""
    sequence: Sequence
    annotations: list[FrameAnnotation] = field(default_factory=list)
    tracklets: dict[int, Tracklet] = field(default_factory=dict)


def _parse_seqinfo(seq_dir: Path) -> dict:
    """Parse seqinfo.ini from a sequence directory."""
    ini_path = seq_dir / "seqinfo.ini"
    if not ini_path.exists():
        return {}
    config = configparser.ConfigParser()
    config.read(str(ini_path))
    info = dict(config["Sequence"]) if "Sequence" in config else {}
    return info


def _parse_gt(gt_file: Path) -> list[FrameAnnotation]:
    """Parse gt.txt file into FrameAnnotation list.

    Format: frame, id, x, y, w, h, conf, class, visibility
    """
    annotations = []
    if not gt_file.exists():
        return annotations
    with open(gt_file) as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 6:
                continue
            row = [x.strip() for x in row]
            frame_id = int(row[0])
            track_id = int(row[1])
            x, y, w, h = float(row[2]), float(row[3]), float(row[4]), float(row[5])
            confidence = float(row[6]) if len(row) > 6 else 1.0
            class_id = int(row[7]) if len(row) > 7 else 1
            visibility = float(row[8]) if len(row) > 8 else 1.0
            annotations.append(FrameAnnotation(
                frame_id=frame_id,
                track_id=track_id,
                bbox=[x, y, w, h],
                confidence=confidence,
                class_id=class_id,
                visibility=visibility,
            ))
    return annotations


def _compute_iou_simple(box1: list[float], box2: list[float]) -> float:
    """Compute IoU between two [x,y,w,h] boxes."""
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    xa = max(x1, x2)
    ya = max(y1, y2)
    xb = min(x1 + w1, x2 + w2)
    yb = min(y1 + h1, y2 + h2)
    inter = max(0, xb - xa) * max(0, yb - ya)
    area1 = w1 * h1
    area2 = w2 * h2
    union = area1 + area2 - inter
    if union <= 0:
        return 0.0
    return inter / union


class MOTChallengeDataset:
    """MOTChallenge dataset reader."""

    def __init__(self, root: Path, split: str = "train") -> None:
        self.root = Path(root)
        self.split = split
        self._sequences: dict[str, Sequence] = {}
        self._seq_data_cache: dict[str, SequenceData] = {}

    def list_sequences(self) -> list[Sequence]:
        """List available sequences."""
        if self._sequences:
            return list(self._sequences.values())

        split_dir = self.root / self.split if (self.root / self.split).exists() else self.root
        if not split_dir.exists():
            return []

        sequences = []
        for seq_dir in sorted(split_dir.iterdir()):
            if not seq_dir.is_dir():
                continue
            # Skip non-sequence dirs
            if not (seq_dir / "img1").exists():
                continue

            info = _parse_seqinfo(seq_dir)
            gt_file = seq_dir / "gt" / "gt.txt"

            seq = Sequence(
                seq_id=seq_dir.name,
                root=seq_dir,
                img_dir=seq_dir / "img1",
                gt_file=gt_file,
                seq_length=int(info.get("seqlength", 0)),
                img_width=int(info.get("imwidth", 0)),
                img_height=int(info.get("imheight", 0)),
                fps=int(info.get("framerate", 30)),
                detector=info.get("name", "").split("-")[-1] if "-" in info.get("name", "") else "",
            )

            # If seq_length is 0, count images
            if seq.seq_length == 0 and seq.img_dir.exists():
                seq.seq_length = len(list(seq.img_dir.glob("*.jpg"))) + len(list(seq.img_dir.glob("*.png")))

            self._sequences[seq.seq_id] = seq
            sequences.append(seq)

        return sequences

    def load_sequence(self, seq_id: str) -> SequenceData:
        """Load a sequence with GT annotations."""
        if seq_id in self._seq_data_cache:
            return self._seq_data_cache[seq_id]

        if not self._sequences:
            self.list_sequences()

        if seq_id not in self._sequences:
            raise KeyError(f"Unknown sequence: {seq_id}")

        seq = self._sequences[seq_id]
        annotations = _parse_gt(seq.gt_file)

        # Build tracklets
        tracklets: dict[int, Tracklet] = {}
        for ann in annotations:
            if ann.track_id not in tracklets:
                tracklets[ann.track_id] = Tracklet(
                    track_id=ann.track_id,
                    sequence_id=seq_id,
                    start_frame=ann.frame_id,
                    end_frame=ann.frame_id,
                )
            t = tracklets[ann.track_id]
            t.annotations.append(ann)
            t.start_frame = min(t.start_frame, ann.frame_id)
            t.end_frame = max(t.end_frame, ann.frame_id)

        seq_data = SequenceData(
            sequence=seq,
            annotations=annotations,
            tracklets=tracklets,
        )
        self._seq_data_cache[seq_id] = seq_data
        return seq_data

    def get_frame(self, seq_id: str, frame_id: int) -> np.ndarray:
        """Load a single frame image."""
        if not self._sequences:
            self.list_sequences()

        if seq_id not in self._sequences:
            raise KeyError(f"Unknown sequence: {seq_id}")

        seq = self._sequences[seq_id]
        # MOT17 uses 6-digit zero-padded filenames
        img_path = seq.img_dir / f"{frame_id:06d}.jpg"
        if not img_path.exists():
            img_path = seq.img_dir / f"{frame_id:06d}.png"
        if not img_path.exists():
            raise FileNotFoundError(f"Frame not found: {img_path}")

        frame = cv2.imread(str(img_path))
        if frame is None:
            raise IOError(f"Failed to read frame: {img_path}")
        return frame

    def get_tracklets(
        self, seq_id: str, min_length: int = 60, min_visibility: float = 0.5
    ) -> list[Tracklet]:
        """Extract SOT tracklets from GT annotations.

        Filters by visibility >= min_visibility and tracklet length >= min_length.
        """
        seq_data = self.load_sequence(seq_id)

        tracklets = []
        for tid, tracklet in seq_data.tracklets.items():
            # Filter annotations by visibility
            visible_anns = [
                a for a in tracklet.annotations if a.visibility >= min_visibility
            ]
            if len(visible_anns) < min_length:
                continue

            filtered = Tracklet(
                track_id=tid,
                sequence_id=seq_id,
                annotations=visible_anns,
                start_frame=visible_anns[0].frame_id,
                end_frame=visible_anns[-1].frame_id,
            )
            tracklets.append(filtered)

        return tracklets

    def select_best_detector(self, seq_id: str) -> str:
        """Auto-select best detector variant by IoU with GT.

        Compares detection files from different detector variants against GT
        and returns the variant with highest mean IoU.
        """
        if not self._sequences:
            self.list_sequences()

        seq = self._sequences.get(seq_id)
        if seq is None:
            raise KeyError(f"Unknown sequence: {seq_id}")

        # Look for detector variants in parent directory
        parent = seq.root.parent
        base_name = seq_id.rsplit("-", 1)[0] if "-" in seq_id else seq_id

        best_detector = ""
        best_iou = -1.0

        for variant_dir in sorted(parent.iterdir()):
            if not variant_dir.is_dir() or not variant_dir.name.startswith(base_name):
                continue
            det_file = variant_dir / "det" / "det.txt"
            if not det_file.exists():
                continue

            # Parse detections
            dets = _parse_gt(det_file)  # Same CSV format
            gt_anns = _parse_gt(seq.gt_file)

            # Compute mean IoU between matched dets and GT per frame
            gt_by_frame: dict[int, list[FrameAnnotation]] = {}
            for ann in gt_anns:
                gt_by_frame.setdefault(ann.frame_id, []).append(ann)

            ious = []
            for det in dets:
                gt_frame = gt_by_frame.get(det.frame_id, [])
                if not gt_frame:
                    continue
                max_iou = max(_compute_iou_simple(det.bbox, gt.bbox) for gt in gt_frame)
                ious.append(max_iou)

            mean_iou = sum(ious) / len(ious) if ious else 0.0
            detector_name = variant_dir.name.split("-")[-1] if "-" in variant_dir.name else variant_dir.name
            if mean_iou > best_iou:
                best_iou = mean_iou
                best_detector = detector_name

        return best_detector
