"""Court models (#173): the 25 FIBA landmarks as keypoints (YOLOv8-pose) and the court lines by
class (U-Net). Both were trained on DeepSportRadar with synthetic camera poses (#170, #174).

The models are loaded lazily from local weights only (never downloaded during a run, #108); the
loaders can be injected so that the logic around them is tested without a GPU.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from playreveal.config import CourtModelsConfig
from playreveal.court.court_lines import LINE_CLASSES
from playreveal.court.landmarks import COURT_LANDMARKS
from playreveal.court.line_fit import LineMaps, distance_maps
from playreveal.offline import disable_ultralytics_telemetry, enforce_offline, require_local_weights

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32) * 255
PAD_GREY = 114
_HOW = "docs/OPERATIONS.md, court models"

LineNetwork = Callable[[np.ndarray], np.ndarray]  # (3, H, W) normalised RGB -> (classes, H, W) logits


def keypoints_from_pose(data: np.ndarray, min_confidence: float) -> dict[str, tuple[float, float]]:
    """Landmark id -> pixel of the points scored at least `min_confidence` (rows: x, y, score)."""
    if len(data) != len(COURT_LANDMARKS):
        raise ValueError(f"expected {len(COURT_LANDMARKS)} court keypoints, got {len(data)}")
    return {lm.id: (float(x), float(y)) for lm, (x, y, conf) in zip(COURT_LANDMARKS, data, strict=True)
            if conf >= min_confidence}


def line_input(bgr: np.ndarray) -> np.ndarray:
    """Normalised RGB (3, H, W) float32, padded with grey to multiples of 32 (the U-Net's stride)."""
    import cv2  # noqa: PLC0415 (lazy)

    h, w = bgr.shape[:2]
    padded = cv2.copyMakeBorder(bgr, 0, (-h) % 32, 0, (-w) % 32, cv2.BORDER_CONSTANT, value=(PAD_GREY,) * 3)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32)
    return np.ascontiguousarray(((rgb - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1))


def line_maps_from_logits(logits: np.ndarray, scale: float) -> LineMaps:
    """Per-class distance maps (from the most likely class of each pixel) and class probabilities."""
    shifted = np.exp(logits - logits.max(axis=0, keepdims=True))
    probability = shifted / shifted.sum(axis=0, keepdims=True)
    labels = probability.argmax(axis=0).astype(np.uint8)
    return LineMaps(distance=distance_maps(labels), scale=scale, probability=probability[1:].astype(np.float64))


def build_line_network(encoder: str, pretrained: bool = False) -> Any:
    """The U-Net of the line model; `pretrained` (ImageNet encoder, downloaded) is for training only."""
    import segmentation_models_pytorch as smp  # noqa: PLC0415 (lazy, heavy)

    return smp.Unet(encoder, encoder_weights="imagenet" if pretrained else None, classes=len(LINE_CLASSES))


class CourtKeypointModel:
    """The 25 FIBA landmarks found in a frame, in its pixels."""

    def __init__(self, weights: Path, cfg: CourtModelsConfig, device: str,
                 loader: Callable[[], Any] | None = None) -> None:
        self._weights, self._cfg, self._device = weights, cfg, device
        self._loader = loader or self._load
        self._model: Any = None

    def _load(self) -> Any:
        enforce_offline()
        from ultralytics import YOLO  # type: ignore[attr-defined]  # noqa: PLC0415 (lazy, heavy)

        disable_ultralytics_telemetry()
        require_local_weights(self._weights, how=_HOW)
        return YOLO(str(self._weights))

    def predict(self, bgr: np.ndarray) -> dict[str, tuple[float, float]]:
        if self._model is None:
            self._model = self._loader()
        result = self._model.predict(bgr, imgsz=self._cfg.keypoint_imgsz, conf=self._cfg.keypoint_box_conf,
                                     device=self._device, verbose=False)[0]
        if result.keypoints is None or len(result.keypoints.data) == 0:
            return {}
        return keypoints_from_pose(result.keypoints.data[0].cpu().numpy(), self._cfg.keypoint_min_conf)


class CourtLineModel:
    """Per-class line maps of a frame, computed at `line_work_width`."""

    def __init__(self, weights: Path, cfg: CourtModelsConfig, device: str,
                 loader: Callable[[], LineNetwork] | None = None) -> None:
        self._weights, self._cfg, self._device = weights, cfg, device
        self._loader = loader or self._load
        self._network: LineNetwork | None = None

    def _load(self) -> LineNetwork:
        require_local_weights(self._weights, how=_HOW)
        import torch  # noqa: PLC0415 (lazy, heavy)

        net = build_line_network(self._cfg.line_encoder)
        net.load_state_dict(torch.load(self._weights, map_location="cpu", weights_only=True))
        net = net.to(self._device).eval()
        use_amp = self._device.startswith("cuda")

        def run(x: np.ndarray) -> np.ndarray:
            with torch.no_grad(), torch.autocast(self._device.split(":")[0], enabled=use_amp):
                out = net(torch.from_numpy(x)[None].to(self._device))
            logits: np.ndarray = out[0].float().cpu().numpy()
            return logits

        return run

    def maps(self, bgr: np.ndarray) -> LineMaps:
        import cv2  # noqa: PLC0415 (lazy)

        if self._network is None:
            self._network = self._loader()
        scale = self._cfg.line_work_width / bgr.shape[1]
        h = round(bgr.shape[0] * scale)
        small = cv2.resize(bgr, (self._cfg.line_work_width, h), interpolation=cv2.INTER_AREA)
        logits = self._network(line_input(small))[:, :h, : self._cfg.line_work_width]
        return line_maps_from_logits(logits, scale)
