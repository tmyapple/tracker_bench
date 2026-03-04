"""YOLOv8 ONNX detector implementation."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from tracker_bench.detectors.base_detector import BaseDetector, Detection


def _letterbox(img: np.ndarray, new_shape: int = 640) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Letterbox resize maintaining aspect ratio."""
    h, w = img.shape[:2]
    scale = min(new_shape / h, new_shape / w)
    new_h, new_w = int(h * scale), int(w * scale)
    img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_h = new_shape - new_h
    pad_w = new_shape - new_w
    top = pad_h // 2
    left = pad_w // 2

    img_padded = cv2.copyMakeBorder(
        img_resized, top, pad_h - top, left, pad_w - left,
        cv2.BORDER_CONSTANT, value=(114, 114, 114),
    )
    return img_padded, scale, (left, top)


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """Non-maximum suppression.

    Args:
        boxes: (N, 4) array in [x1, y1, x2, y2] format.
        scores: (N,) array of confidence scores.
        iou_threshold: IoU threshold for suppression.

    Returns:
        Array of indices to keep.
    """
    if len(boxes) == 0:
        return np.array([], dtype=int)

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)

    order = scores.argsort()[::-1]
    keep = []

    while len(order) > 0:
        i = order[0]
        keep.append(i)

        if len(order) == 1:
            break

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-7)

        mask = iou <= iou_threshold
        order = order[1:][mask]

    return np.array(keep, dtype=int)


class YOLOv8OnnxDetector(BaseDetector):
    """YOLOv8 detector using ONNX Runtime inference."""

    def __init__(self, model_path: Path | None = None) -> None:
        self.model_path = model_path
        self.session = None
        self.confidence = 0.5
        self.nms_threshold = 0.45
        self.classes: list[int] = [0]
        self.input_size = 640

    def initialize(self, config: dict) -> None:
        """Initialize ONNX inference session."""
        import onnxruntime as ort

        if self.model_path is None:
            self.model_path = Path(config.get("model_path", "yolov8m.onnx"))

        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")

        self.confidence = config.get("confidence", 0.5)
        self.nms_threshold = config.get("nms_threshold", 0.45)
        self.classes = config.get("classes", [0])

        providers = []
        if "CUDAExecutionProvider" in ort.get_available_providers():
            providers.append("CUDAExecutionProvider")
        providers.append("CPUExecutionProvider")

        self.session = ort.InferenceSession(str(self.model_path), providers=providers)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Run YOLOv8 detection on a frame."""
        if self.session is None:
            raise RuntimeError("Detector not initialized. Call initialize() first.")

        orig_h, orig_w = frame.shape[:2]

        # Preprocess: letterbox, BGR->RGB, normalize, HWC->CHW
        img, scale, (pad_left, pad_top) = _letterbox(frame, self.input_size)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))  # HWC -> CHW
        img = np.expand_dims(img, 0)  # Add batch dim

        # Inference
        input_name = self.session.get_inputs()[0].name
        outputs = self.session.run(None, {input_name: img})

        # Decode: YOLOv8 output shape is (1, 84, 8400) or (1, num_classes+4, num_boxes)
        output = outputs[0]
        if output.ndim == 3:
            output = output[0]  # Remove batch dim -> (84, 8400)

        # Transpose if needed: we want (num_boxes, 84)
        if output.shape[0] < output.shape[1]:
            output = output.T  # (8400, 84)

        # Split: first 4 are cx, cy, w, h; rest are class scores
        boxes_cxcywh = output[:, :4]
        class_scores = output[:, 4:]

        # Get best class per box
        class_ids = np.argmax(class_scores, axis=1)
        confidences = np.max(class_scores, axis=1)

        # Filter by confidence
        mask = confidences >= self.confidence
        # Filter by class
        class_mask = np.isin(class_ids, self.classes)
        mask = mask & class_mask

        boxes_cxcywh = boxes_cxcywh[mask]
        confidences = confidences[mask]
        class_ids = class_ids[mask]

        if len(boxes_cxcywh) == 0:
            return []

        # Convert cx,cy,w,h -> x1,y1,x2,y2
        x1 = boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] / 2
        y1 = boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] / 2
        x2 = boxes_cxcywh[:, 0] + boxes_cxcywh[:, 2] / 2
        y2 = boxes_cxcywh[:, 1] + boxes_cxcywh[:, 3] / 2
        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)

        # NMS
        keep = _nms(boxes_xyxy, confidences, self.nms_threshold)
        boxes_xyxy = boxes_xyxy[keep]
        confidences = confidences[keep]
        class_ids = class_ids[keep]

        # Rescale to original image coordinates
        boxes_xyxy[:, [0, 2]] = (boxes_xyxy[:, [0, 2]] - pad_left) / scale
        boxes_xyxy[:, [1, 3]] = (boxes_xyxy[:, [1, 3]] - pad_top) / scale

        # Clip to image bounds
        boxes_xyxy[:, [0, 2]] = np.clip(boxes_xyxy[:, [0, 2]], 0, orig_w)
        boxes_xyxy[:, [1, 3]] = np.clip(boxes_xyxy[:, [1, 3]], 0, orig_h)

        # Convert to [x, y, w, h]
        detections = []
        for i in range(len(boxes_xyxy)):
            bx1, by1, bx2, by2 = boxes_xyxy[i]
            bbox = [float(bx1), float(by1), float(bx2 - bx1), float(by2 - by1)]
            detections.append(Detection(
                bbox=bbox,
                score=float(confidences[i]),
                class_id=int(class_ids[i]),
            ))

        return detections

    def shutdown(self) -> None:
        """Release ONNX session."""
        self.session = None

    @property
    def name(self) -> str:
        return "yolov8"
