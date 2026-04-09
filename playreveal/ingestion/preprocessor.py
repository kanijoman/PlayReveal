"""Frame preprocessor: resizes a VideoFrame for the detector.

Single responsibility: spatial transform + scale factor bookkeeping.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from playreveal.ingestion.video_reader import VideoFrame


@dataclass(frozen=True)
class ProcessedFrame:
    source_frame: VideoFrame
    bgr_resized: np.ndarray
    scale_x: float  # original_width  / resized_width
    scale_y: float  # original_height / resized_height


class FramePreprocessor:
    """Resizes frames to a fixed target size for the YOLO detector.

    scale_x / scale_y allow converting detector bbox coordinates back to the
    original frame coordinate space, which is required for homography mapping.
    """

    def __init__(self, target_size: tuple[int, int] = (1280, 720)) -> None:
        self._target_w, self._target_h = target_size

    def process(self, frame: VideoFrame) -> ProcessedFrame:
        h, w = frame.bgr.shape[:2]
        resized = cv2.resize(frame.bgr, (self._target_w, self._target_h))
        return ProcessedFrame(
            source_frame=frame,
            bgr_resized=resized,
            scale_x=w / self._target_w,
            scale_y=h / self._target_h,
        )
