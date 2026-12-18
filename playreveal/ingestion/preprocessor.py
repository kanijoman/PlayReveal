"""Frame preprocessor: resizes a VideoFrame for the detector.

Single responsibility: spatial transform + scale factor bookkeeping.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from playreveal.ingestion.video_reader import VideoFrame


@dataclass(frozen=True)
class ProcessedFrame:
    """A frame plus the scale to the detector's working size; the resize itself is on demand.

    The local detector takes ``source_frame.bgr`` (its own letterbox does the resizing, #114), so
    only the serverless detector ever pays for ``bgr_resized``.
    """

    source_frame: VideoFrame
    scale_x: float = 1.0  # original_width  / resized_width
    scale_y: float = 1.0  # original_height / resized_height
    _resized: np.ndarray | None = field(default=None, repr=False, compare=False)

    @property
    def bgr_resized(self) -> np.ndarray:
        if self._resized is None:
            import cv2  # noqa: PLC0415 (lazy)

            h, w = self.source_frame.bgr.shape[:2]
            resized = cv2.resize(self.source_frame.bgr, (round(w / self.scale_x), round(h / self.scale_y)))
            object.__setattr__(self, "_resized", resized)  # frozen dataclass: cache past __setattr__
        return self._resized  # type: ignore[return-value]


class FramePreprocessor:
    """Describes the fixed working size of the detector (frames are resized lazily).

    scale_x / scale_y allow converting detector bbox coordinates back to the
    original frame coordinate space, which is required for homography mapping.
    """

    def __init__(self, target_size: tuple[int, int] = (1280, 720)) -> None:
        self._target_w, self._target_h = target_size

    def process(self, frame: VideoFrame) -> ProcessedFrame:
        h, w = frame.bgr.shape[:2]
        return ProcessedFrame(
            source_frame=frame,
            scale_x=w / self._target_w,
            scale_y=h / self._target_h,
        )
