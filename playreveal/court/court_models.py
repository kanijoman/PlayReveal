"""The court line model (#173, #188): which line of the court, if any, is painted at each pixel (U-Net).

It learnt from pictures of real halls, as a camera in the stands would see them and with the floors of many
others (`scripts/court_samples.py`): only the lines of today's court count, whatever their colour.

It is loaded lazily from local weights only (never downloaded during a run, #108); the loader can be
injected so that the logic around it is tested without a GPU.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from playreveal.config import CourtModelsConfig
from playreveal.court.court_lines import LINE_CLASSES
from playreveal.offline import require_local_weights

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32) * 255
PAD_GREY = 114
HOW_TO_GET_THEM = "docs/OPERATIONS.md, court line model"

LineNetwork = Callable[[np.ndarray], np.ndarray]  # (3, H, W) normalised RGB -> (H, W) most likely class, uint8


def line_input(bgr: np.ndarray) -> np.ndarray:
    """Normalised RGB (3, H, W) float32, padded with grey to multiples of 32 (the U-Net's stride)."""
    import cv2  # noqa: PLC0415 (lazy)

    h, w = bgr.shape[:2]
    padded = cv2.copyMakeBorder(bgr, 0, (-h) % 32, 0, (-w) % 32, cv2.BORDER_CONSTANT, value=(PAD_GREY,) * 3)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32)
    return np.ascontiguousarray(((rgb - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1))


def build_line_network(encoder: str, pretrained: bool = False) -> Any:
    """The U-Net of the line model; `pretrained` (ImageNet encoder, downloaded) is for training only."""
    import segmentation_models_pytorch as smp  # noqa: PLC0415 (lazy, heavy)

    return smp.Unet(encoder, encoder_weights="imagenet" if pretrained else None, classes=len(LINE_CLASSES))


class CourtLineModel:
    """The court lines of a frame, seen at `line_work_width` whatever the size of the video."""

    def __init__(self, weights: Path, cfg: CourtModelsConfig, device: str,
                 loader: Callable[[], LineNetwork] | None = None) -> None:
        self._weights, self._cfg, self._device = weights, cfg, device
        self._loader = loader or self._load
        self._network: LineNetwork | None = None

    def _load(self) -> LineNetwork:
        require_local_weights(self._weights, how=HOW_TO_GET_THEM)
        import torch  # noqa: PLC0415 (lazy, heavy)

        net = build_line_network(self._cfg.line_encoder)
        net.load_state_dict(torch.load(self._weights, map_location="cpu", weights_only=True))
        net = net.to(self._device).eval()
        use_amp = self._device.startswith("cuda")

        def run(x: np.ndarray) -> np.ndarray:
            with torch.no_grad(), torch.autocast(self._device.split(":")[0], enabled=use_amp):
                logits = net(torch.from_numpy(x)[None].to(self._device))[0]
            classes: np.ndarray = logits.argmax(dim=0).to(torch.uint8).cpu().numpy()
            return classes

        return run

    def labels(self, bgr: np.ndarray) -> np.ndarray:
        """The class (`court_lines.LINE_CLASSES`; 0: no line) of each pixel of the frame, `line_work_width` wide."""
        import cv2  # noqa: PLC0415 (lazy)

        if self._network is None:
            self._network = self._loader()
        width = self._cfg.line_work_width
        height = round(bgr.shape[0] * width / bgr.shape[1])
        way = cv2.INTER_AREA if width < bgr.shape[1] else cv2.INTER_LINEAR
        return self._network(line_input(cv2.resize(bgr, (width, height), interpolation=way)))[:height, :width]
