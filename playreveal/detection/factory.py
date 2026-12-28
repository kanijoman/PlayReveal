"""The detector a configuration asks for: one place instead of the pipeline's branching."""

from __future__ import annotations

import os
from pathlib import Path

from playreveal.config import Phase1Config
from playreveal.detection.detector import Detector
from playreveal.detection.rfdetr_detector import RfDetrPlayerDetector, fetch_command, rfdetr_weights
from playreveal.detection.roboflow_detector import RoboflowPlayerDetector
from playreveal.detection.yolo_detector import PlayerDetector


def build_detector(cfg: Phase1Config, *, with_ball: bool = True) -> Detector:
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


def detector_weights(cfg: Phase1Config) -> dict[Path, str]:
    """The files that `build_detector` would load and how to get each; the hosted detector has none here."""
    if cfg.roboflow_model_id:
        return {}
    if cfg.detector_backend == "rfdetr":
        return {rfdetr_weights(cfg.rfdetr_size, cfg.rfdetr_weights_dir): fetch_command(cfg.rfdetr_size)}
    return {path: "docs/OPERATIONS.md, YOLO" for path in (cfg.model_path, cfg.ball_model_path) if path is not None}
