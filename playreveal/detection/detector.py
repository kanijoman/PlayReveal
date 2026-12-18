"""YOLOv8 player/ball detector wrapper.

Single responsibility: run inference and return a DetectionBatch.
Models are loaded by load() (eagerly, before the first frame) so that missing
or corrupt weights fail the run with ModelLoadError instead of an empty analysis.
On a per-frame inference failure detect() logs a warning and returns an empty
batch — the pipeline must continue even with degraded frames.

Class mapping is inferred from the model's `names` dict with the exact names of
class_names.CLASS_BY_NAME ("person", "player", "referee" → PLAYER; "ball",
"sports ball", "basketball" → BALL). Any other name, "baseball bat" included, is
ignored; a model with no recognised class logs a warning.

Falls back to COCO IDs (0=person, 32=sports ball) for generic models.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from playreveal.detection.class_names import class_for_name
from playreveal.detection.failures import FailureTally
from playreveal.detection.models import (
    BoundingBox,
    Detection,
    DetectionBatch,
    DetectionClass,
)
from playreveal.ingestion.preprocessor import ProcessedFrame
from playreveal.offline import (
    disable_ultralytics_telemetry,
    enforce_offline,
    require_local_weights,
)

if TYPE_CHECKING:
    pass  # ultralytics imported lazily

logger = logging.getLogger(__name__)

_COCO_CLASS_MAP: dict[int, DetectionClass] = {
    0: DetectionClass.PLAYER,   # person
    32: DetectionClass.BALL,    # sports ball
}


class ModelLoadError(RuntimeError):
    """Raised when a detection model cannot be loaded (missing or corrupt weights)."""

    def __init__(self, path: Path, cause: BaseException) -> None:
        super().__init__(f"Cannot load detection model '{path}': {cause}")
        self.path = path


def _valid_box(
    x1: float, y1: float, x2: float, y2: float, scale: tuple[float, float] = (1.0, 1.0)
) -> BoundingBox | None:
    """Box scaled by *scale*, or None when degenerate (a bad box costs only itself)."""
    if x2 <= x1 or y2 <= y1:
        return None
    return BoundingBox(x_min=x1, y_min=y1, x_max=x2, y_max=y2).scale(*scale)


def _build_class_map(names: dict[int, str]) -> dict[int, DetectionClass]:
    """Build YOLO class-id → DetectionClass map from model class names (exact names, see class_names)."""
    mapping = {idx: cls for idx, name in names.items() if (cls := class_for_name(name)) is not None}
    if names and not mapping:
        logger.warning("Model has no recognised class (names: %s): every detection will be ignored", sorted(names.values()))
    return mapping


class PlayerDetector:
    """Wraps a YOLOv8 model for player and ball detection.

    Call load() before processing frames; detect() loads lazily as a fallback.
    When *ball_model_path* is provided a second YOLO model is loaded and run on
    each frame; only BALL detections from it are merged into the batch.
    """

    def __init__(
        self,
        model_path: Path,
        confidence_threshold: float = 0.45,
        device: str = "cpu",
        ball_model_path: Path | None = None,
        imgsz: int = 640,
    ) -> None:
        self._imgsz = imgsz
        self._model_path = model_path
        self._confidence_threshold = confidence_threshold
        self._device = device
        self._ball_model_path = ball_model_path
        self._model: object | None = None
        self._ball_model: object | None = None
        self.failures = FailureTally()
        self._class_map: dict[int, DetectionClass] = _COCO_CLASS_MAP
        self._ball_class_map: dict[int, DetectionClass] = _COCO_CLASS_MAP

    def _load_model(self) -> object:
        enforce_offline()
        from ultralytics import YOLO  # type: ignore[attr-defined]

        disable_ultralytics_telemetry()
        require_local_weights(self._model_path)
        model = YOLO(str(self._model_path))
        model.to(self._device)

        # Build class map from the model's own class names when available.
        if hasattr(model, "names") and model.names:
            self._class_map = _build_class_map(model.names)
            logger.info(
                "Loaded model class map: %s",
                {v: k for k, v in self._class_map.items()},
            )
        else:
            self._class_map = _COCO_CLASS_MAP
            logger.info("Using COCO fallback class map.")

        return model

    def _load_ball_model(self) -> object:
        enforce_offline()
        from ultralytics import YOLO  # type: ignore[attr-defined]

        disable_ultralytics_telemetry()
        if self._ball_model_path is None:
            raise ValueError("No ball model path configured")
        require_local_weights(self._ball_model_path)
        model = YOLO(str(self._ball_model_path))
        model.to(self._device)
        if hasattr(model, "names") and model.names:
            self._ball_class_map = _build_class_map(model.names)
            logger.info("Ball model class map: %s", self._ball_class_map)
        else:
            self._ball_class_map = _COCO_CLASS_MAP
        return model

    def load(self) -> None:
        """Load every configured model now. Raises ModelLoadError naming the path."""
        if self._model is None:
            self._model = _load_or_raise(self._load_model, self._model_path)
        if self._ball_model_path is not None and self._ball_model is None:
            self._ball_model = _load_or_raise(self._load_ball_model, self._ball_model_path)

    @property
    def model(self) -> object:
        if self._model is None:
            self._model = self._load_model()
        return self._model

    def detect(self, frame: ProcessedFrame) -> DetectionBatch:
        """Run inference. Returns empty batch on error — never raises."""
        try:
            batch = self._run_inference(frame)
            self.failures.record(None)
            return batch
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Inference failed on frame %d — returning empty batch",
                frame.source_frame.index,
                exc_info=self.failures.record(exc),
            )
            return DetectionBatch(
                frame_idx=frame.source_frame.index,
                timestamp_ms=frame.source_frame.timestamp_ms,
                detections=[],
            )

    def _extract_detections(
        self,
        results: list[object],
        frame: ProcessedFrame,
        class_map: dict[int, DetectionClass],
        only_class: DetectionClass | None = None,
    ) -> list[Detection]:
        """Parse YOLO results into Detection objects, optionally filtering by class."""
        detections: list[Detection] = []
        for result in results:
            boxes = result.boxes  # type: ignore[attr-defined]
            if boxes is None:
                continue
            for box in boxes:
                cls_id = int(box.cls[0])
                det_class = class_map.get(cls_id)
                if det_class is None:
                    continue
                if only_class is not None and det_class != only_class:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                bbox = _valid_box(x1, y1, x2, y2)  # predicted on the original frame: already in its pixels
                if bbox is None:
                    continue
                detections.append(
                    Detection(
                        frame_idx=frame.source_frame.index,
                        timestamp_ms=frame.source_frame.timestamp_ms,
                        bbox=bbox,
                        detection_class=det_class,
                        confidence=conf,
                    )
                )
        return detections

    def _run_inference(self, frame: ProcessedFrame) -> DetectionBatch:
        # The original frame: the model's own letterbox resizes it keeping the aspect ratio and the
        # boxes come back in original pixels (a resize to 1280x720 first squashed non-16:9 video).
        primary_results = self.model.predict(  # type: ignore[attr-defined]
            frame.source_frame.bgr,
            conf=self._confidence_threshold,
            imgsz=self._imgsz,
            verbose=False,
        )
        detections = self._extract_detections(primary_results, frame, self._class_map)

        if self._ball_model_path is not None:
            if self._ball_model is None:
                self._ball_model = self._load_ball_model()
            ball_results = self._ball_model.predict(  # type: ignore[attr-defined]
                frame.source_frame.bgr,
                conf=self._confidence_threshold,
                imgsz=self._imgsz,
                verbose=False,
            )
            ball_detections = self._extract_detections(
                ball_results, frame, self._ball_class_map, only_class=DetectionClass.BALL
            )
            detections = detections + ball_detections

        return DetectionBatch(
            frame_idx=frame.source_frame.index,
            timestamp_ms=frame.source_frame.timestamp_ms,
            detections=detections,
        )


def _load_or_raise(loader: Callable[[], object], path: Path) -> object:
    try:
        return loader()
    except Exception as exc:  # noqa: BLE001 - any loader failure means unusable weights
        raise ModelLoadError(path, exc) from exc


class RoboflowPlayerDetector:
    """Calls the Roboflow Serverless Inference API for player/ball detection.

    Requires internet. Loads the model on first detect() call.
    Bboxes from Roboflow are (cx, cy, w, h) — converted to (x_min, y_min, x_max, y_max).
    """

    _API_URL = "https://serverless.roboflow.com"

    def __init__(
        self,
        model_id: str,
        api_key: str,
        confidence_threshold: float = 0.45,
    ) -> None:
        self._model_id = model_id
        self._api_key = api_key
        self._confidence_threshold = confidence_threshold
        self._client: object | None = None
        self.failures = FailureTally()

    def load(self) -> None:
        """Create the API client now (no weights are loaded locally)."""
        self._get_client()

    def _get_client(self) -> object:
        if self._client is None:
            from inference_sdk import InferenceHTTPClient

            self._client = InferenceHTTPClient(
                api_url=self._API_URL,
                api_key=self._api_key,
            )
            logger.info("Roboflow inference client ready (model=%s)", self._model_id)
        return self._client

    def detect(self, frame: ProcessedFrame) -> DetectionBatch:
        """Run inference via Roboflow API. Returns empty batch on error."""
        try:
            batch = self._run_inference(frame)
            self.failures.record(None)
            return batch
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Roboflow inference failed on frame %d — returning empty batch",
                frame.source_frame.index,
                exc_info=self.failures.record(exc),
            )
            return DetectionBatch(
                frame_idx=frame.source_frame.index,
                timestamp_ms=frame.source_frame.timestamp_ms,
                detections=[],
            )

    def _run_inference(self, frame: ProcessedFrame) -> DetectionBatch:
        client = self._get_client()
        result = client.infer(  # type: ignore[attr-defined]
            frame.bgr_resized,
            model_id=self._model_id,
        )
        detections: list[Detection] = []
        for pred in result.get("predictions", []):
            if pred.get("confidence", 0.0) < self._confidence_threshold:
                continue
            det_class = class_for_name(pred.get("class", ""))
            if det_class is None:
                continue
            # Roboflow returns center-based bbox
            cx, cy = pred["x"], pred["y"]
            w, h = pred["width"], pred["height"]
            bbox = _valid_box(
                cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, (frame.scale_x, frame.scale_y)
            )
            if bbox is None:
                continue
            detections.append(
                Detection(
                    frame_idx=frame.source_frame.index,
                    timestamp_ms=frame.source_frame.timestamp_ms,
                    bbox=bbox,
                    detection_class=det_class,
                    confidence=float(pred["confidence"]),
                )
            )
        return DetectionBatch(
            frame_idx=frame.source_frame.index,
            timestamp_ms=frame.source_frame.timestamp_ms,
            detections=detections,
        )

