"""Debug recording: video export and per-frame CSV."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np


class DebugRecorder:
    """Record debug session artifacts."""

    def __init__(
        self,
        output_dir: Path,
        record_video: bool = False,
        fps: int = 30,
        frame_size: tuple[int, int] = (640, 480),
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.record_video = record_video
        self.fps = fps
        self.frame_size = frame_size  # (width, height)

        self._csv_path = self.output_dir / "per_frame.csv"
        self._csv_file = open(self._csv_path, "w", newline="")
        self._csv_writer = csv.writer(self._csv_file)
        self._csv_writer.writerow(["frame_id", "x", "y", "w", "h", "ok", "iou", "center_error"])

        self._video_writer = None
        if record_video:
            video_path = self.output_dir / "overlay.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
            # Use .avi for MJPG compatibility
            video_path = self.output_dir / "overlay.avi"
            self._video_writer = cv2.VideoWriter(
                str(video_path), fourcc, fps, frame_size
            )

    def record_frame(
        self,
        frame_id: int,
        bbox: list[float],
        ok: bool,
        iou: float,
        center_error: float,
    ) -> None:
        """Record a frame's tracking result."""
        x, y, w, h = bbox if ok else [0, 0, 0, 0]
        self._csv_writer.writerow([
            frame_id, f"{x:.2f}", f"{y:.2f}", f"{w:.2f}", f"{h:.2f}",
            int(ok), f"{iou:.4f}", f"{center_error:.2f}",
        ])

    def write_video_frame(self, frame: np.ndarray) -> None:
        """Write a frame to the video file."""
        if self._video_writer is not None:
            self._video_writer.write(frame)

    def finalize(self) -> None:
        """Close all resources."""
        self._csv_file.close()
        if self._video_writer is not None:
            self._video_writer.release()
            self._video_writer = None
