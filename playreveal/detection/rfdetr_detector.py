"""RF-DETR (Apache 2.0) person and ball detector, the default one (#158).

The pretrained COCO checkpoints detect ``person`` (1) and ``sports ball`` (37); a fine-tuned model (#21) will bring its
own classes. ``rfdetr`` is imported lazily.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any, Literal

from playreveal.detection.detector import Detector, Found, load_or_raise
from playreveal.detection.models import DetectionClass
from playreveal.ingestion.preprocessor import ProcessedFrame
from playreveal.offline import require_local_weights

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


class RfDetrPlayerDetector(Detector):
    """RF-DETR of a given size on the original frame (the model resizes internally)."""

    def __init__(
        self, size: RfDetrSize, weights_dir: Path, confidence_threshold: float = 0.45, device: str = "cpu"
    ) -> None:
        super().__init__(confidence_threshold)
        self.size = size
        self._weights = rfdetr_weights(size, weights_dir)
        self._device = device
        self._model: Any = None

    def load(self) -> None:
        """Load the local checkpoint now; it is never downloaded during a run (#108)."""
        if self._model is None:
            self._model = load_or_raise(self._loaded, self._weights)

    def _loaded(self) -> Any:
        require_local_weights(self._weights, how=fetch_command(self.size))
        import rfdetr

        return getattr(rfdetr, f"RFDETR{self.size.capitalize()}")(device=self._device, pretrain_weights=str(self._weights))

    def _find(self, frames: Sequence[ProcessedFrame]) -> list[list[Found]]:
        import cv2

        self.load()
        # OpenCV frames are BGR, RF-DETR expects RGB. Not with numpy: copying a reversed axis takes it 5 ms a frame (#60).
        pictures = [cv2.cvtColor(frame.source_frame.bgr, cv2.COLOR_BGR2RGB) for frame in frames]
        with _half_precision(self._device):
            found = self._model.predict(pictures, threshold=self._confidence_threshold, include_source_image=False)
        return [[(corners, _COCO_CLASSES.get(int(number)), float(confidence)) for corners, confidence, number in zip(
            seen.xyxy.tolist(), seen.confidence.tolist(), seen.class_id.tolist(), strict=True)] for seen in found]


def _half_precision(device: str) -> AbstractContextManager[Any]:
    """On an NVIDIA GPU, float16 where PyTorch knows that it does no harm: it is faster and the boxes move 0.03 px. With
    the whole model in float16 they move ten times more (#60)."""
    import torch

    return torch.autocast("cuda", dtype=torch.float16) if device.startswith("cuda") else nullcontext()
