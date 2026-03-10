"""Tests for MOT17 dataset verification."""

from __future__ import annotations

import configparser
from pathlib import Path

import cv2
import numpy as np
import pytest

from tracker_bench.datasets import verify as verify_mod
from tracker_bench.datasets.verify import (
    EXPECTED_SEQUENCES,
    MOT17_TRAIN_EXPECTED,
    VerifyReport,
    verify_mot17,
)

# Small synthetic expected metadata for tests
_SYNTHETIC_WIDTH = 64
_SYNTHETIC_HEIGHT = 48
_SYNTHETIC_FRAMES = 3
_SYNTHETIC_EXPECTED = {
    scene: {
        "seq_length": _SYNTHETIC_FRAMES,
        "width": _SYNTHETIC_WIDTH,
        "height": _SYNTHETIC_HEIGHT,
        "fps": meta["fps"],
    }
    for scene, meta in MOT17_TRAIN_EXPECTED.items()
}


@pytest.fixture(autouse=True)
def _patch_expected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch expected metadata so synthetic 3-frame datasets pass."""
    monkeypatch.setattr(verify_mod, "MOT17_TRAIN_EXPECTED", _SYNTHETIC_EXPECTED)


def _make_synthetic_mot17(
    root: Path,
    sequences: list[str] | None = None,
    num_frames: int = _SYNTHETIC_FRAMES,
    split: str = "train",
) -> Path:
    """Create a minimal valid MOT17 directory structure."""
    if sequences is None:
        sequences = list(EXPECTED_SEQUENCES)

    split_dir = root / split

    for seq_id in sequences:
        seq_dir = split_dir / seq_id
        img_dir = seq_dir / "img1"
        gt_dir = seq_dir / "gt"
        img_dir.mkdir(parents=True)
        gt_dir.mkdir(parents=True)

        # Determine expected metadata from scene name
        parts = seq_id.split("-")
        scene = "-".join(parts[:2])
        expected = _SYNTHETIC_EXPECTED.get(scene, {})
        width = expected.get("width", _SYNTHETIC_WIDTH)
        height = expected.get("height", _SYNTHETIC_HEIGHT)
        fps = expected.get("fps", 30)

        # Write seqinfo.ini matching synthetic expected values
        config = configparser.ConfigParser()
        config["Sequence"] = {
            "name": seq_id,
            "imDir": "img1",
            "frameRate": str(fps),
            "seqLength": str(num_frames),
            "imWidth": str(width),
            "imHeight": str(height),
            "imExt": ".jpg",
        }
        with open(seq_dir / "seqinfo.ini", "w") as f:
            config.write(f)

        # Write tiny images
        for i in range(1, num_frames + 1):
            img = np.zeros((height, width, 3), dtype=np.uint8)
            cv2.imwrite(str(img_dir / f"{i:06d}.jpg"), img)

        # Write gt.txt with a few annotations
        gt_lines = []
        for i in range(1, num_frames + 1):
            gt_lines.append(f"{i},1,10.0,20.0,30.0,40.0,1,1,1.0\n")
            gt_lines.append(f"{i},2,50.0,60.0,30.0,40.0,1,1,0.8\n")
        with open(gt_dir / "gt.txt", "w") as f:
            f.writelines(gt_lines)

    return root


class TestVerifyClean:
    """Tests with a complete, valid synthetic dataset."""

    def test_verify_clean(self, tmp_path: Path) -> None:
        root = _make_synthetic_mot17(tmp_path)
        report = verify_mot17(root)
        assert report.ok
        assert len(report.sequences_found) == 21
        assert report.sequences_missing == []
        assert report.sequences_extra == []
        assert report.total_frames == 21 * 3  # 21 seqs * 3 frames
        assert report.total_gt_boxes == 21 * 3 * 2  # 21 seqs * 3 frames * 2 tracks
        assert report.total_tracks == 2  # track IDs 1 and 2

    def test_summary_no_issues(self, tmp_path: Path) -> None:
        root = _make_synthetic_mot17(tmp_path)
        report = verify_mot17(root)
        summary = report.summary()
        assert "No issues found" in summary
        assert "21 / 21" in summary


class TestVerifyMissingSequence:
    """Tests with missing sequences."""

    def test_verify_missing_sequence(self, tmp_path: Path) -> None:
        # Create all but one sequence
        seqs = [s for s in EXPECTED_SEQUENCES if s != "MOT17-02-DPM"]
        root = _make_synthetic_mot17(tmp_path, sequences=seqs)
        report = verify_mot17(root)
        assert not report.ok
        assert "MOT17-02-DPM" in report.sequences_missing
        assert any("Missing sequence: MOT17-02-DPM" in i for i in report.issues)

    def test_verify_empty_root(self, tmp_path: Path) -> None:
        """Nonexistent root should report all 21 missing."""
        report = verify_mot17(tmp_path / "nonexistent")
        assert not report.ok
        assert len(report.sequences_missing) == 21
        assert report.total_frames == 0


class TestVerifyFrameCount:
    """Tests for frame count mismatches."""

    def test_verify_wrong_frame_count(self, tmp_path: Path) -> None:
        root = _make_synthetic_mot17(tmp_path)
        # Delete one image from first sequence to create mismatch
        seq_dir = tmp_path / "train" / EXPECTED_SEQUENCES[0] / "img1"
        images = sorted(seq_dir.glob("*.jpg"))
        images[-1].unlink()
        report = verify_mot17(root)
        assert not report.ok
        assert any("found 2 images, expected 3" in i for i in report.issues)


class TestVerifyMissingGT:
    """Tests for missing or corrupt GT files."""

    def test_verify_missing_gt(self, tmp_path: Path) -> None:
        root = _make_synthetic_mot17(tmp_path)
        gt_file = tmp_path / "train" / EXPECTED_SEQUENCES[0] / "gt" / "gt.txt"
        gt_file.unlink()
        report = verify_mot17(root)
        assert not report.ok
        assert any("missing gt/gt.txt" in i for i in report.issues)


class TestVerifyBadSeqinfo:
    """Tests for corrupt seqinfo.ini."""

    def test_verify_bad_seqinfo(self, tmp_path: Path) -> None:
        root = _make_synthetic_mot17(tmp_path)
        ini_file = tmp_path / "train" / EXPECTED_SEQUENCES[0] / "seqinfo.ini"
        ini_file.write_text("this is not valid ini content\n[nope\n")
        report = verify_mot17(root)
        assert not report.ok
        assert any("failed to parse seqinfo.ini" in i for i in report.issues)


class TestVerifyReport:
    """Tests for VerifyReport dataclass."""

    def test_ok_property(self) -> None:
        report = VerifyReport()
        assert report.ok
        report.issues.append("something wrong")
        assert not report.ok

    def test_summary_with_issues(self) -> None:
        report = VerifyReport(
            issues=["bad thing 1", "bad thing 2"],
            sequences_missing=["MOT17-02-DPM"],
        )
        summary = report.summary()
        assert "Issues (2)" in summary
        assert "Missing sequences (1)" in summary
        assert "bad thing 1" in summary
