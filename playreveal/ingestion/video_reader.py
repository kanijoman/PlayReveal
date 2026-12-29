"""Video reader: opens a video file and yields standardised frames.

Single responsibility: frame iteration with optional FPS downsampling.
No detection, tracking, or business logic.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from itertools import count, dropwhile, islice
from pathlib import Path
from typing import Any

import numpy as np

_RUN_UP_MS = 2000.0  # a jump into a video lands around where it was asked: it is asked for this much earlier
_KNOWN_AGAIN = 50  # frames already read that have to come again, one by one, to know where it landed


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

    def missing(self, delivered: int) -> int:
        """Frames that the file announces and never came, if frames() has only yielded *delivered*: it was cut short or
        cannot be read whole (#109). None of a file that announces nothing."""
        return max(0, self.metadata.total_frames - delivered * self._step())

    def _open(self) -> Any:
        import cv2  # noqa: PLC0415 (lazy)

        cap = cv2.VideoCapture(str(self._path))
        if not cap.isOpened():
            raise VideoReadError(f"Cannot open video: {self._path}")
        return cap

    def _read_metadata(self) -> VideoMetadata:
        import cv2  # noqa: PLC0415 (lazy)

        cap = self._open()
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

    def source_number(self, index: int) -> int:
        """Which frame of the file is that one of those that `frames` gives."""
        return index * self._step()

    def pictures_at(self, numbers: Iterable[int]) -> Iterator[tuple[int, np.ndarray]]:
        """Those source frames, jumping to each: its number and its picture (BGR). One that cannot be read is left out."""
        import cv2  # noqa: PLC0415 (lazy)

        cap = self._open()
        try:
            for number in numbers:
                cap.set(cv2.CAP_PROP_POS_FRAMES, number)
                ok, bgr = cap.read()
                if ok:
                    yield number, bgr
        finally:
            cap.release()

    def pictures_along(self, numbers: Iterable[int]) -> Iterator[tuple[int, np.ndarray]]:
        """The same as `pictures_at`, in order and going by the frames in between, which are not turned into pictures: it takes
        a third of the time when one out of twenty is asked for."""
        wanted, cap = sorted(set(numbers), reverse=True), self._open()
        try:
            for number in count():
                if not wanted or not cap.grab():
                    break
                if number == wanted[-1]:
                    ok, bgr = cap.retrieve()
                    if ok:
                        yield number, bgr
                    wanted.pop()
        finally:
            cap.release()

    def frames(self, after: Sequence[float] = ()) -> Iterator[VideoFrame]:
        """Yields VideoFrame objects, downsampled to target_fps.

        *after* are the instants of the first ones, when they have already been read: it goes on with the next (#17).
        """
        import cv2  # noqa: PLC0415 (lazy)

        step = self._step()
        cap, source_idx = self._open_after(after)
        try:
            # grab() advances without decoding to BGR: frames the resampling drops are never converted.
            while cap.grab():
                if source_idx % step == 0:
                    ok, bgr = cap.retrieve()
                    if not ok:
                        break  # decode failure: the frame counts as missing
                    yield VideoFrame(index=source_idx // step, timestamp_ms=cap.get(cv2.CAP_PROP_POS_MSEC), bgr=bgr)
                source_idx += 1
        finally:
            cap.release()

    def _open_after(self, instants: Sequence[float]) -> tuple[Any, int]:
        """The video as if the frames of those *instants*, the first that `frames` yields, had just been read, and how many
        of the file that is."""
        import cv2  # noqa: PLC0415 (lazy)

        cap = self._open()
        if not len(instants):
            return cap, 0
        gone_by, last = (len(instants) - 1) * self._step() + 1, list(instants[-_KNOWN_AGAIN:])
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, last[0] - _RUN_UP_MS))
        if not self._come_next(cap, last):  # a file without an index, or whose instants repeat: they are counted
            cap.release()
            cap = self._open()
            for _ in range(gone_by):
                cap.grab()
        return cap, gone_by

    def _come_next(self, cap: Any, instants: Sequence[float]) -> bool:
        """Read on from where *cap* is up to the last of those *instants*. False if they do not come, all and in a row."""
        import cv2  # noqa: PLC0415 (lazy)

        read = iter(lambda: cap.get(cv2.CAP_PROP_POS_MSEC) if cap.grab() else None, None)
        from_the_first = dropwhile(lambda instant: instant < instants[0], read)
        step = self._step()
        return list(islice(from_the_first, 0, (len(instants) - 1) * step + 1, step)) == instants
