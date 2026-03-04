"""Tests for detector interface and implementations."""

import numpy as np
import pytest

from tracker_bench.detectors.base_detector import BaseDetector, Detection
from tracker_bench.detectors.registry import DetectorRegistry
from tracker_bench.detectors.yolov8_onnx import _letterbox, _nms, YOLOv8OnnxDetector


def test_detector_abc_cannot_instantiate():
    """BaseDetector cannot be instantiated."""
    with pytest.raises(TypeError):
        BaseDetector()


def test_detection_fields():
    """Detection has correct fields."""
    det = Detection(bbox=[10.0, 20.0, 30.0, 40.0], score=0.95, class_id=0)
    assert det.bbox == [10.0, 20.0, 30.0, 40.0]
    assert det.score == 0.95
    assert det.class_id == 0


def test_registry_lists_yolov8():
    """DetectorRegistry has yolov8 registered."""
    assert "yolov8" in DetectorRegistry.list()


def test_missing_model_raises():
    """YOLOv8 raises FileNotFoundError for missing model."""
    det = YOLOv8OnnxDetector(model_path=None)
    try:
        import onnxruntime  # noqa: F401
    except (ImportError, AttributeError):
        pytest.skip("onnxruntime not available in this environment")
    with pytest.raises(FileNotFoundError):
        det.initialize({"model_path": "/nonexistent/model.onnx"})


def test_letterbox_aspect():
    """Letterbox preserves aspect ratio."""
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    result, scale, (pad_left, pad_top) = _letterbox(img, 640)
    assert result.shape == (640, 640, 3)
    # Width fits exactly (640 -> 640), height scaled
    assert scale == pytest.approx(1.0)


def test_letterbox_square():
    """Square image needs no padding."""
    img = np.zeros((640, 640, 3), dtype=np.uint8)
    result, scale, (pad_left, pad_top) = _letterbox(img, 640)
    assert result.shape == (640, 640, 3)
    assert scale == pytest.approx(1.0)
    assert pad_left == 0
    assert pad_top == 0


def test_nms_basic():
    """NMS keeps best non-overlapping boxes."""
    boxes = np.array([
        [0, 0, 10, 10],
        [1, 1, 11, 11],  # high overlap with box 0
        [50, 50, 60, 60],  # no overlap
    ], dtype=np.float32)
    scores = np.array([0.9, 0.8, 0.7])
    keep = _nms(boxes, scores, 0.5)
    assert 0 in keep  # highest score
    assert 2 in keep  # no overlap
    assert len(keep) == 2


def test_nms_empty():
    """NMS on empty input returns empty."""
    boxes = np.array([], dtype=np.float32).reshape(0, 4)
    scores = np.array([], dtype=np.float32)
    keep = _nms(boxes, scores, 0.5)
    assert len(keep) == 0
