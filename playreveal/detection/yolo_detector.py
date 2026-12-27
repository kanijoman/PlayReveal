"""YOLOv8 (Ultralytics) person and ball detector, to compare with the default one.

What each class of a model is comes from its own names (`class_names.class_map`); without names, from the COCO ids.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from playreveal.detection.class_names import class_map
from playreveal.detection.detector import Detector, Found, load_or_raise
from playreveal.detection.models import DetectionClass
from playreveal.ingestion.preprocessor import ProcessedFrame
from playreveal.offline import (
    disable_ultralytics_telemetry,
    enforce_offline,
    require_local_weights,
)

logger = logging.getLogger(__name__)

_COCO_CLASSES: dict[int, DetectionClass] = {0: DetectionClass.PLAYER, 32: DetectionClass.BALL}  # person, sports ball


@dataclass(frozen=True)
class _Yolo:
    model: Any
    classes: dict[int, DetectionClass]


class PlayerDetector(Detector):
    """A YOLOv8 model and, with *ball_model_path*, a second one that only looks for the ball."""

    def __init__(
        self,
        model_path: Path,
        confidence_threshold: float = 0.45,
        device: str = "cpu",
        ball_model_path: Path | None = None,
        imgsz: int = 640,
    ) -> None:
        super().__init__(confidence_threshold)
        self._imgsz = imgsz
        self._model_path = model_path
        self._device = device
        self._ball_model_path = ball_model_path
        self._everything: _Yolo | None = None
        self._ball: _Yolo | None = None

    def load(self) -> None:
        if self._everything is None:
            self._everything = load_or_raise(lambda: self._loaded(self._model_path), self._model_path)
        ball_path = self._ball_model_path
        if self._ball is None and ball_path is not None:
            self._ball = load_or_raise(lambda: self._loaded(ball_path), ball_path)

    def _loaded(self, path: Path) -> _Yolo:
        enforce_offline()
        from ultralytics import YOLO  # type: ignore[attr-defined]

        disable_ultralytics_telemetry()
        require_local_weights(path)
        model = YOLO(str(path))
        model.to(self._device)
        names = getattr(model, "names", None)
        classes = class_map(names) if names else _COCO_CLASSES
        logger.info("Classes of %s: %s", path.name, classes)
        return _Yolo(model, classes)

    def _find(self, frames: Sequence[ProcessedFrame]) -> list[list[Found]]:
        self.load()
        assert self._everything is not None  # load() raises instead of leaving it unset
        found = self._seen_by(self._everything, frames)
        if self._ball is not None:
            for seen, balls in zip(found, self._seen_by(self._ball, frames), strict=True):
                seen += [one for one in balls if one[1] is DetectionClass.BALL]
        return found

    def _seen_by(self, yolo: _Yolo, frames: Sequence[ProcessedFrame]) -> list[list[Found]]:
        # The original frames: the model's own letterbox resizes them keeping the aspect ratio and the
        # boxes come back in original pixels (a resize to 1280x720 first squashed non-16:9 video).
        results = yolo.model.predict(
            [frame.source_frame.bgr for frame in frames], conf=self._confidence_threshold, imgsz=self._imgsz, verbose=False)
        return [[(box.xyxy[0].tolist(), yolo.classes.get(int(box.cls[0])), float(box.conf[0])) for box in result.boxes or ()]
                for result in results]
