"""The weights that an analysis loads, known before it starts (#158): without them it fails once the video is in."""

from __future__ import annotations

from pathlib import Path

from playreveal.config import Phase1Config
from playreveal.court.court_models import HOW_TO_GET_THEM
from playreveal.detection.factory import detector_weights
from playreveal.identification import looks


def missing_weights(cfg: Phase1Config) -> dict[Path, str]:
    """The files that an analysis with *cfg* would load and are not on disk, each with how to get it."""
    needed = detector_weights(cfg)
    needed[cfg.looks.weights / looks.WEIGHTS_FILE] = looks.HOW_TO_GET_THEM
    if cfg.auto_calibration:
        needed[cfg.court_models.line_weights] = HOW_TO_GET_THEM
    return {path: how for path, how in needed.items() if not path.is_file()}
