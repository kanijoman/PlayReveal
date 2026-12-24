"""RF-DETR (Apache 2.0) person/ball detector, the default one (#158).

Same contract as ``PlayerDetector``: ``load()`` eagerly (unusable weights stop the run with
``ModelLoadError``), ``detect()`` never raises (a failed frame is an empty batch, counted in
``failures``). The pretrained COCO checkpoints detect ``person`` (1) and ``sports ball`` (37); a
fine-tuned model (#21) will bring its own classes. ``rfdetr`` is imported lazily.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

from playreveal.detection.detector import ModelLoadError, _valid_box
from playreveal.detection.failures import FailureTally
from playreveal.detection.models import Detection, DetectionBatch, DetectionClass
from playreveal.ingestion.preprocessor import ProcessedFrame
from playreveal.offline import require_local_weights

logger = logging.getLogger(__name__)

RfDetrSize = Literal["nano", "small", "base", "medium", "large"]

# Checkpoint file of each size in the weights directory (where RF-DETR itself caches them).
RFDETR_WEIGHTS: dict[str, str] = {
    "nano": "rf-detr-nano.pth", "small": "rf-detr-small.pth", "base": "rf-detr-base.pth",
    "medium": "rf-detr-medium.pth", "large": "rf-detr-large-2026.pth",
}

# COCO category ids, as RF-DETR returns them (not dense indices).
_COCO_CLASSES: dict[int, DetectionClass] = {1: DetectionClass.PLAYER, 37: DetectionClass.BALL}


def rfdetr_weights(size: RfDetrSize, weights_dir: Path) -> Path:
    """The checkpoint of a size. Absolute: RF-DETR reads a bare file name as its own cache, where it would download."""
    return Path(weights_dir).expanduser().resolve() / RFDETR_WEIGHTS[size]


def fetch_command(size: RfDetrSize) -> str:
    """The order that downloads it, on purpose."""
    return f"python scripts/fetch_rfdetr_weights.py --size {size}"


class RfDetrPlayerDetector:
    """RF-DETR of a given size on the original frame (the model resizes internally)."""

    def __init__(
        self, size: RfDetrSize, weights_dir: Path, confidence_threshold: float = 0.45, device: str = "cpu"
    ) -> None:
        self.size = size
        self._weights = rfdetr_weights(size, weights_dir)
        self._confidence_threshold = confidence_threshold
        self._device = device
        self._model: object | None = None
        self.failures = FailureTally()

    def load(self) -> None:
        """Load the local checkpoint now. Raises ModelLoadError; it is never downloaded during a run (#108)."""
        if self._model is not None:
            return
        try:
            require_local_weights(self._weights, how=fetch_command(self.size))
            import rfdetr

            self._model = getattr(rfdetr, f"RFDETR{self.size.capitalize()}")(
                device=self._device, pretrain_weights=str(self._weights)
            )
        except Exception as exc:  # noqa: BLE001 - any failure means unusable weights
            raise ModelLoadError(self._weights, exc) from exc

    def detect(self, frame: ProcessedFrame) -> DetectionBatch:
        """Run inference. Returns an empty batch on error: never raises."""
        try:
            batch = self._run_inference(frame)
            self.failures.record(None)
            return batch
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "RF-DETR inference failed on frame %d: returning an empty batch",
                frame.source_frame.index,
                exc_info=self.failures.record(exc),
            )
            return DetectionBatch(
                frame_idx=frame.source_frame.index, timestamp_ms=frame.source_frame.timestamp_ms, detections=[]
            )

    def _run_inference(self, frame: ProcessedFrame) -> DetectionBatch:
        import cv2

        if self._model is None:
            self.load()
        assert self._model is not None  # load() raises instead of leaving it unset
        # OpenCV frames are BGR, RF-DETR expects RGB. Not with numpy: copying a reversed axis takes it 5 ms a frame (#60).
        rgb = cv2.cvtColor(frame.source_frame.bgr, cv2.COLOR_BGR2RGB)
        result = self._model.predict(  # type: ignore[attr-defined]
            rgb, threshold=self._confidence_threshold, include_source_image=False
        )
        detections: list[Detection] = []
        for (x1, y1, x2, y2), conf, cls_id in zip(
            result.xyxy.tolist(), result.confidence.tolist(), result.class_id.tolist(), strict=True
        ):
            det_class = _COCO_CLASSES.get(int(cls_id))
            bbox = _valid_box(x1, y1, x2, y2)
            if det_class is None or bbox is None:
                continue
            detections.append(Detection(
                frame_idx=frame.source_frame.index, timestamp_ms=frame.source_frame.timestamp_ms,
                bbox=bbox, detection_class=det_class, confidence=float(conf),
            ))
        return DetectionBatch(
            frame_idx=frame.source_frame.index, timestamp_ms=frame.source_frame.timestamp_ms, detections=detections
        )
