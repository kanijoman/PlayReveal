"""What every detector does the same way: what it promises to the pipeline, and what happens when a frame fails."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import TypeVar

from playreveal.detection.failures import FailureTally
from playreveal.detection.models import BoundingBox, Detection, DetectionBatch, DetectionClass
from playreveal.ingestion.preprocessor import ProcessedFrame

logger = logging.getLogger(__name__)

# What a model finds: the corners (x_min, y_min, x_max, y_max) in pixels of the video, what it is (None: nothing that
# is looked for) and how sure it is.
Found = tuple[Sequence[float], DetectionClass | None, float]

_T = TypeVar("_T")


class ModelLoadError(RuntimeError):
    """Raised when a detection model cannot be loaded (missing or corrupt weights)."""

    def __init__(self, path: Path, cause: BaseException) -> None:
        super().__init__(f"Cannot load detection model '{path}': {cause}")
        self.path = path


def load_or_raise(loader: Callable[[], _T], path: Path) -> _T:
    """What *loader* gives; any failure of it means unusable weights: ModelLoadError, which names *path*."""
    try:
        return loader()
    except Exception as exc:  # noqa: BLE001
        raise ModelLoadError(path, exc) from exc


class Detector(ABC):
    """Finds the people and the ball in the frames of a video.

    `load` goes first: without its weights a run has to stop there, not end with an empty analysis. From then on nothing
    raises: a frame that fails is one where nothing was found, counted in `failures`, and the analysis goes on.
    """

    def __init__(self, confidence_threshold: float) -> None:
        self._confidence_threshold = confidence_threshold
        self.failures = FailureTally()

    @abstractmethod
    def load(self) -> None:
        """Get everything ready now. Raises ModelLoadError. Doing it again does nothing."""

    @abstractmethod
    def _find(self, frames: Sequence[ProcessedFrame]) -> list[list[Found]]:
        """What the model finds in each of some frames, seen at once. It may raise."""

    def detect(self, frame: ProcessedFrame) -> DetectionBatch:
        """The people and the ball of a frame."""
        return self.detect_batch([frame])[0]

    def detect_batch(self, frames: Sequence[ProcessedFrame]) -> list[DetectionBatch]:
        """Those of several frames, seen at once: a GPU takes much less than one by one (#60).

        If that fails, each is seen on its own, so that only the ones at fault are lost.
        """
        if not frames:
            return []
        try:
            found = [_batch(frame, seen) for frame, seen in zip(frames, self._find(frames), strict=True)]
        except Exception as exc:  # noqa: BLE001
            who, first = type(self).__name__, frames[0].source_frame.index
            if len(frames) > 1:
                logger.warning("%s failed on %d frames at once, from %d on: one by one, then (%s)", who, len(frames), first, exc)
                return [batch for frame in frames for batch in self.detect_batch([frame])]
            logger.warning("%s failed on frame %d: nothing is found in it", who, first, exc_info=self.failures.record(exc))
            return [_batch(frames[0], [])]
        for _ in frames:
            self.failures.record(None)
        return found


def _batch(frame: ProcessedFrame, seen: Iterable[Found]) -> DetectionBatch:
    """What was found in a frame that is looked for."""
    return DetectionBatch(
        frame_idx=frame.source_frame.index, timestamp_ms=frame.source_frame.timestamp_ms,
        detections=[wanted for one in seen if (wanted := _wanted(frame, *one)) is not None])


def _wanted(
    frame: ProcessedFrame, corners: Sequence[float], what: DetectionClass | None, confidence: float
) -> Detection | None:
    """What was found, if it is one of the classes and its box has some area: a bad box costs only itself."""
    x_min, y_min, x_max, y_max = corners
    if what is None or x_max <= x_min or y_max <= y_min:
        return None
    return Detection(
        frame_idx=frame.source_frame.index, timestamp_ms=frame.source_frame.timestamp_ms, detection_class=what,
        bbox=BoundingBox(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max), confidence=confidence)
