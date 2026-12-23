"""The detector a configuration asks for: one place instead of the pipeline's branching."""

from __future__ import annotations

import os

from playreveal.config import Phase1Config
from playreveal.detection.detector import PlayerDetector, RoboflowPlayerDetector
from playreveal.detection.rfdetr_detector import RfDetrPlayerDetector

AnyDetector = PlayerDetector | RoboflowPlayerDetector | RfDetrPlayerDetector


def build_detector(cfg: Phase1Config, *, with_ball: bool = True) -> AnyDetector:
    """Hosted Roboflow when ``roboflow_model_id`` is set, else the local ``detector_backend``.

    Nothing is loaded here: the caller runs ``load()`` to fail fast on unusable weights. Without
    *with_ball* the second model that looks for it, if there is one, is left out.
    """
    if cfg.roboflow_model_id:
        api_key = os.getenv("ROBOFLOW_API_KEY", "")
        if not api_key:
            raise RuntimeError("roboflow_model_id is set but ROBOFLOW_API_KEY env var is missing")
        return RoboflowPlayerDetector(
            model_id=cfg.roboflow_model_id, api_key=api_key, confidence_threshold=cfg.confidence_threshold
        )
    if cfg.detector_backend == "rfdetr":
        return RfDetrPlayerDetector(
            size=cfg.rfdetr_size, weights_dir=cfg.rfdetr_weights_dir,
            confidence_threshold=cfg.confidence_threshold, device=cfg.device,
        )
    return PlayerDetector(
        model_path=cfg.model_path,
        confidence_threshold=cfg.confidence_threshold,
        device=cfg.device,
        ball_model_path=cfg.ball_model_path if with_ball else None,
        imgsz=cfg.detector_imgsz,
    )
