"""Video reader: opens a video file and yields standardised frames.

Single responsibility: frame iteration with optional FPS downsampling.
No detection, tracking, or business logic.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


class VideoReadError(Exception):
    """Raised when a video file cannot be opened or read."""


@dataclass(frozen=True)
class VideoMetadata:
    fps: float
    total_frames: int
    width: int
    height: int
    duration_s: float


@dataclass(frozen=True)
class VideoFrame:
    index: int  # 0-based index in the *resampled* stream
    timestamp_ms: float  # timestamp in the original video
    bgr: np.ndarray  # HxWx3 uint8

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, VideoFrame):
            return NotImplemented
        return self.index == other.index and self.timestamp_ms == other.timestamp_ms

    def __hash__(self) -> int:
        return hash((self.index, self.timestamp_ms))


class VideoReader:
    """Reads a video file and yields VideoFrame objects.

    If target_fps < source fps, frames are downsampled by stepping.
    If target_fps >= source fps, every frame is yielded.
    """

    def __init__(self, path: Path, target_fps: float = 25.0) -> None:
        if not path.exists():
            raise VideoReadError(f"Video file not found: {path}")
        self._path = path
        self._target_fps = target_fps
        self._metadata: VideoMetadata | None = None

    @property
    def metadata(self) -> VideoMetadata:
        if self._metadata is None:
            self._metadata = self._read_metadata()
        return self._metadata

    @property
    def effective_fps(self) -> float:
        """Frame rate of the yielded (resampled) stream: source fps / step."""
        return self.metadata.fps / self._step()

    @property
    def effective_total_frames(self) -> int:
        """Number of frames frames() yields, from the container's frame count."""
        return math.ceil(self.metadata.total_frames / self._step())

    def _read_metadata(self) -> VideoMetadata:
        cap = cv2.VideoCapture(str(self._path))
        if not cap.isOpened():
            raise VideoReadError(f"Cannot open video: {self._path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        return VideoMetadata(
            fps=fps,
            total_frames=total,
            width=width,
            height=height,
            duration_s=total / fps if fps > 0 else 0.0,
        )

    def _step(self) -> int:
        """Number of source frames to skip between yielded frames."""
        source_fps = self.metadata.fps
        if self._target_fps >= source_fps:
            return 1
        return max(1, round(source_fps / self._target_fps))

    def frames(self) -> Iterator[VideoFrame]:
        """Yields VideoFrame objects, downsampled to target_fps."""
        cap = cv2.VideoCapture(str(self._path))
        if not cap.isOpened():
            raise VideoReadError(f"Cannot open video: {self._path}")

        step = self._step()
        source_idx = 0
        output_idx = 0
        try:
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                if source_idx % step == 0:
                    timestamp_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                    yield VideoFrame(
                        index=output_idx,
                        timestamp_ms=timestamp_ms,
                        bgr=bgr,
                    )
                    output_idx += 1
                source_idx += 1
        finally:
            cap.release()
