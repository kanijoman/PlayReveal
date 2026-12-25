"""Video reader: opens a video file and yields standardised frames.

Single responsibility: frame iteration with optional FPS downsampling.
No detection, tracking, or business logic.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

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
        # Filled by frames(): what the container promised vs what it delivered (#109).
        self._expected_source_frames = 0
        self._source_frames_read = 0
        self._frames_delivered = 0

    @property
    def frames_delivered(self) -> int:
        """Frames frames() has yielded so far (the resampled stream)."""
        return self._frames_delivered

    @property
    def missing_source_frames(self) -> int:
        """Source frames the container announced but frames() could not read (0 if it announced none)."""
        if self._expected_source_frames <= 0:
            return 0
        return max(0, self._expected_source_frames - self._source_frames_read)

    @property
    def missing_ratio(self) -> float:
        """Fraction of the announced source frames that were never read (truncated file, read error)."""
        if self._expected_source_frames <= 0:
            return 0.0
        return self.missing_source_frames / self._expected_source_frames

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
        import cv2  # noqa: PLC0415 (lazy)

        cap = cv2.VideoCapture(str(self._path))
        if not cap.isOpened():
            raise VideoReadError(f"Cannot open video: {self._path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or not math.isfinite(fps) or fps <= 0:
            cap.release()
            raise VideoReadError(
                f"The container of {self._path} reports no fps: convert it to a constant-fps MP4 first"
            )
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

    def pictures_at(self, numbers: Iterable[int]) -> Iterator[tuple[int, np.ndarray]]:
        """Those source frames, jumping to each: its number and its picture (BGR). One that cannot be read is left out."""
        import cv2  # noqa: PLC0415 (lazy)

        cap = cv2.VideoCapture(str(self._path))
        if not cap.isOpened():
            raise VideoReadError(f"Cannot open video: {self._path}")
        try:
            for number in numbers:
                cap.set(cv2.CAP_PROP_POS_FRAMES, number)
                ok, bgr = cap.read()
                if ok:
                    yield number, bgr
        finally:
            cap.release()

    def frames(self) -> Iterator[VideoFrame]:
        """Yields VideoFrame objects, downsampled to target_fps."""
        import cv2  # noqa: PLC0415 (lazy)

        cap = cv2.VideoCapture(str(self._path))
        if not cap.isOpened():
            raise VideoReadError(f"Cannot open video: {self._path}")

        step = self._step()
        source_idx = 0
        output_idx = 0
        self._expected_source_frames = self.metadata.total_frames
        self._source_frames_read = self._frames_delivered = 0
        try:
            while True:
                # grab() advances without decoding to BGR: frames the resampling drops are never converted.
                if not cap.grab():
                    break
                if source_idx % step == 0:
                    ok, bgr = cap.retrieve()
                    if not ok:
                        break  # decode failure: the frame counts as missing
                    timestamp_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                    yield VideoFrame(
                        index=output_idx,
                        timestamp_ms=timestamp_ms,
                        bgr=bgr,
                    )
                    output_idx += 1
                    self._frames_delivered = output_idx
                source_idx += 1
                self._source_frames_read = source_idx
        finally:
            cap.release()
