"""MOT17 dataset verification logic."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2

from tracker_bench.datasets.motchallenge import _parse_gt, _parse_seqinfo

# Expected MOT17 train metadata per scene (before detector suffix)
MOT17_TRAIN_EXPECTED = {
    "MOT17-02": {"seq_length": 600, "width": 1920, "height": 1080, "fps": 30},
    "MOT17-04": {"seq_length": 1050, "width": 1920, "height": 1080, "fps": 30},
    "MOT17-05": {"seq_length": 837, "width": 640, "height": 480, "fps": 14},
    "MOT17-09": {"seq_length": 525, "width": 1920, "height": 1080, "fps": 30},
    "MOT17-10": {"seq_length": 654, "width": 1920, "height": 1080, "fps": 30},
    "MOT17-11": {"seq_length": 900, "width": 1920, "height": 1080, "fps": 30},
    "MOT17-13": {"seq_length": 750, "width": 1920, "height": 1080, "fps": 25},
}
DETECTORS = ["DPM", "FRCNN", "SDP"]

# Full 21 expected sequence IDs
EXPECTED_SEQUENCES = sorted(
    f"{scene}-{det}" for scene in MOT17_TRAIN_EXPECTED for det in DETECTORS
)


@dataclass
class VerifyReport:
    """Result of dataset verification."""

    issues: list[str] = field(default_factory=list)
    sequences_found: list[str] = field(default_factory=list)
    sequences_missing: list[str] = field(default_factory=list)
    sequences_extra: list[str] = field(default_factory=list)
    total_frames: int = 0
    total_gt_boxes: int = 0
    total_tracks: int = 0

    @property
    def ok(self) -> bool:
        return len(self.issues) == 0

    def summary(self) -> str:
        lines = []
        lines.append(f"Sequences found: {len(self.sequences_found)} / {len(EXPECTED_SEQUENCES)}")
        lines.append(f"Total frames:    {self.total_frames}")
        lines.append(f"Total GT boxes:  {self.total_gt_boxes}")
        lines.append(f"Total tracks:    {self.total_tracks}")

        if self.sequences_missing:
            lines.append(f"\nMissing sequences ({len(self.sequences_missing)}):")
            for s in self.sequences_missing:
                lines.append(f"  - {s}")

        if self.sequences_extra:
            lines.append(f"\nExtra sequences ({len(self.sequences_extra)}):")
            for s in self.sequences_extra:
                lines.append(f"  - {s}")

        if self.issues:
            lines.append(f"\nIssues ({len(self.issues)}):")
            for issue in self.issues:
                lines.append(f"  - {issue}")
        else:
            lines.append("\nNo issues found. Dataset looks good!")

        return "\n".join(lines)


def verify_mot17(root: Path, split: str = "train") -> VerifyReport:
    """Verify MOT17 dataset integrity.

    Args:
        root: Dataset root directory (should contain train/ subdirectory).
        split: Dataset split to verify (default: "train").

    Returns:
        VerifyReport with issues found and summary statistics.
    """
    report = VerifyReport()
    split_dir = root / split

    if not split_dir.exists():
        report.issues.append(f"Split directory not found: {split_dir}")
        report.sequences_missing = list(EXPECTED_SEQUENCES)
        return report

    # Discover sequences
    found_ids = set()
    for seq_dir in sorted(split_dir.iterdir()):
        if seq_dir.is_dir() and seq_dir.name.startswith("MOT17-"):
            found_ids.add(seq_dir.name)

    expected_set = set(EXPECTED_SEQUENCES)
    report.sequences_found = sorted(found_ids & expected_set | found_ids)
    report.sequences_missing = sorted(expected_set - found_ids)
    report.sequences_extra = sorted(found_ids - expected_set)

    if report.sequences_missing:
        for s in report.sequences_missing:
            report.issues.append(f"Missing sequence: {s}")

    if report.sequences_extra:
        for s in report.sequences_extra:
            report.issues.append(f"Unexpected sequence: {s}")

    all_track_ids: set[int] = set()

    # Verify each found sequence
    for seq_id in sorted(found_ids):
        seq_dir = split_dir / seq_id
        _verify_sequence(seq_dir, seq_id, report, all_track_ids)

    report.total_tracks = len(all_track_ids)
    return report


def _verify_sequence(
    seq_dir: Path,
    seq_id: str,
    report: VerifyReport,
    all_track_ids: set[int],
) -> None:
    """Verify a single sequence directory."""
    img_dir = seq_dir / "img1"
    gt_file = seq_dir / "gt" / "gt.txt"
    ini_file = seq_dir / "seqinfo.ini"

    # Check directory structure
    if not img_dir.exists():
        report.issues.append(f"{seq_id}: missing img1/ directory")
    if not gt_file.exists():
        report.issues.append(f"{seq_id}: missing gt/gt.txt")
    if not ini_file.exists():
        report.issues.append(f"{seq_id}: missing seqinfo.ini")

    # Parse seqinfo.ini
    try:
        info = _parse_seqinfo(seq_dir)
    except Exception:
        info = {}
    if not info:
        report.issues.append(f"{seq_id}: failed to parse seqinfo.ini")
        return

    # Extract scene name (e.g. MOT17-02 from MOT17-02-DPM)
    parts = seq_id.split("-")
    scene = "-".join(parts[:2]) if len(parts) >= 3 else seq_id
    expected = MOT17_TRAIN_EXPECTED.get(scene)

    seq_length_ini = int(info.get("seqlength", 0))
    im_width_ini = int(info.get("imwidth", 0))
    im_height_ini = int(info.get("imheight", 0))
    fps_ini = int(info.get("framerate", 0))

    # Check against expected metadata
    if expected:
        if seq_length_ini != expected["seq_length"]:
            report.issues.append(
                f"{seq_id}: seqLength={seq_length_ini}, expected {expected['seq_length']}"
            )
        if im_width_ini != expected["width"]:
            report.issues.append(
                f"{seq_id}: imWidth={im_width_ini}, expected {expected['width']}"
            )
        if im_height_ini != expected["height"]:
            report.issues.append(
                f"{seq_id}: imHeight={im_height_ini}, expected {expected['height']}"
            )
        if fps_ini != expected["fps"]:
            report.issues.append(
                f"{seq_id}: frameRate={fps_ini}, expected {expected['fps']}"
            )

    # Check frame count
    if img_dir.exists():
        images = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
        actual_count = len(images)
        report.total_frames += actual_count

        expected_count = expected["seq_length"] if expected else seq_length_ini
        if expected_count and actual_count != expected_count:
            report.issues.append(
                f"{seq_id}: found {actual_count} images, expected {expected_count}"
            )

        # Check first image resolution
        if images and im_width_ini and im_height_ini:
            img = cv2.imread(str(images[0]))
            if img is not None:
                h, w = img.shape[:2]
                if w != im_width_ini or h != im_height_ini:
                    report.issues.append(
                        f"{seq_id}: image size {w}x{h}, expected {im_width_ini}x{im_height_ini}"
                    )
            else:
                report.issues.append(f"{seq_id}: failed to read first image {images[0].name}")

    # Check GT
    if gt_file.exists():
        try:
            annotations = _parse_gt(gt_file)
            if not annotations:
                report.issues.append(f"{seq_id}: gt.txt is empty or has no valid rows")
            else:
                report.total_gt_boxes += len(annotations)
                for ann in annotations:
                    all_track_ids.add(ann.track_id)
        except Exception as e:
            report.issues.append(f"{seq_id}: failed to parse gt.txt: {e}")
