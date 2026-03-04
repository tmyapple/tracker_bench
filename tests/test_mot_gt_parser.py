"""Tests for MOT GT parser."""

from pathlib import Path

from tracker_bench.datasets.motchallenge import (
    MOTChallengeDataset,
    _parse_gt,
    Tracklet,
)


def _make_synthetic_sequence(tmp_path, num_frames=100, num_ids=3):
    """Create a synthetic MOT17 sequence structure in tmpdir."""
    seq_dir = tmp_path / "train" / "MOT17-SYNTHETIC"
    (seq_dir / "img1").mkdir(parents=True)
    (seq_dir / "gt").mkdir(parents=True)

    # Write seqinfo.ini
    ini = seq_dir / "seqinfo.ini"
    ini.write_text(
        "[Sequence]\n"
        f"name=MOT17-SYNTHETIC\n"
        f"seqLength={num_frames}\n"
        f"imWidth=640\n"
        f"imHeight=480\n"
        f"frameRate=30\n"
    )

    # Write synthetic gt.txt
    gt_lines = []
    for fid in range(1, num_frames + 1):
        for tid in range(1, num_ids + 1):
            x = 100.0 + tid * 50 + fid * 0.5
            y = 100.0 + tid * 30
            w, h = 80.0, 60.0
            vis = 0.8 if tid <= 2 else 0.3
            gt_lines.append(f"{fid},{tid},{x},{y},{w},{h},1,1,{vis}\n")
    gt_file = seq_dir / "gt" / "gt.txt"
    with open(gt_file, "w") as f:
        f.writelines(gt_lines)

    # Write dummy frame images (1x1 black)
    import cv2
    import numpy as np
    for fid in range(1, num_frames + 1):
        img_path = seq_dir / "img1" / f"{fid:06d}.jpg"
        cv2.imwrite(str(img_path), np.zeros((480, 640, 3), dtype=np.uint8))

    return seq_dir


def test_parse_gt_basic(tmp_path):
    """Parse a synthetic gt.txt and verify annotations."""
    gt_file = tmp_path / "gt.txt"
    gt_file.write_text(
        "1,1,100,200,80,60,1,1,0.9\n"
        "1,2,300,200,80,60,1,1,0.8\n"
        "2,1,102,200,80,60,1,1,0.9\n"
    )
    anns = _parse_gt(gt_file)
    assert len(anns) == 3
    assert anns[0].frame_id == 1
    assert anns[0].track_id == 1
    assert anns[0].bbox == [100.0, 200.0, 80.0, 60.0]
    assert anns[0].visibility == 0.9


def test_parse_gt_empty(tmp_path):
    """Parse empty gt file returns empty list."""
    gt_file = tmp_path / "gt.txt"
    gt_file.write_text("")
    anns = _parse_gt(gt_file)
    assert anns == []


def test_parse_gt_nonexistent(tmp_path):
    """Parse nonexistent gt file returns empty list."""
    anns = _parse_gt(tmp_path / "nonexistent.txt")
    assert anns == []


def test_list_sequences(tmp_path):
    """list_sequences finds synthetic sequence."""
    _make_synthetic_sequence(tmp_path)
    dataset = MOTChallengeDataset(root=tmp_path, split="train")
    seqs = dataset.list_sequences()
    assert len(seqs) == 1
    assert seqs[0].seq_id == "MOT17-SYNTHETIC"
    assert seqs[0].seq_length == 100
    assert seqs[0].img_width == 640


def test_load_sequence(tmp_path):
    """load_sequence parses GT into tracklets."""
    _make_synthetic_sequence(tmp_path, num_frames=50, num_ids=2)
    dataset = MOTChallengeDataset(root=tmp_path, split="train")
    seq_data = dataset.load_sequence("MOT17-SYNTHETIC")
    assert len(seq_data.annotations) == 100  # 50 frames * 2 ids
    assert 1 in seq_data.tracklets
    assert seq_data.tracklets[1].length == 50


def test_get_tracklets_filters(tmp_path):
    """get_tracklets filters by visibility and min length."""
    _make_synthetic_sequence(tmp_path, num_frames=100, num_ids=3)
    dataset = MOTChallengeDataset(root=tmp_path, split="train")
    # ids 1,2 have vis=0.8 (>=0.5), id 3 has vis=0.3 (<0.5)
    tracklets = dataset.get_tracklets("MOT17-SYNTHETIC", min_length=60, min_visibility=0.5)
    track_ids = [t.track_id for t in tracklets]
    assert 1 in track_ids
    assert 2 in track_ids
    assert 3 not in track_ids  # low visibility filtered out


def test_get_frame(tmp_path):
    """get_frame loads synthetic frame."""
    _make_synthetic_sequence(tmp_path)
    dataset = MOTChallengeDataset(root=tmp_path, split="train")
    frame = dataset.get_frame("MOT17-SYNTHETIC", 1)
    assert frame.shape == (480, 640, 3)
