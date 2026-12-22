"""Smoke test (#173): the real court models find the court in an annotated bench frame.

Needs the weights (models/court_keypoints.pt, models/court_lines.pt; docs/OPERATIONS.md) and the
bench clip domusa-caceres-1 (data/bench, outside git).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from playreveal.config import CourtModelsConfig, Phase1Config
from playreveal.court.court_models import CourtKeypointModel, CourtLineModel

_CFG = CourtModelsConfig()
_CLIP = "domusa-caceres-1"
_ANNOTATIONS = Path("data/bench/annotations") / _CLIP / "keypoints.json"

pytestmark = [
    pytest.mark.smoke,
    pytest.mark.skipif(not (_CFG.keypoint_weights.is_file() and _CFG.line_weights.is_file()),
                       reason="court model weights not found"),
    pytest.mark.skipif(not _ANNOTATIONS.is_file(), reason="bench clip annotations not found"),
]


@pytest.fixture(scope="module")
def frame() -> tuple[np.ndarray, dict[str, tuple[float, float]]]:
    import cv2

    from playreveal.evaluation.bench import load_manifest

    clip = load_manifest(Path("bench/manifest.json")).get(_CLIP)
    truth = {int(k): v for k, v in json.loads(_ANNOTATIONS.read_text(encoding="utf-8")).items()}
    index = min(truth)
    cap = cv2.VideoCapture(str(Path("data/bench/clips") / clip.file))
    cap.set(cv2.CAP_PROP_POS_FRAMES, index - 1)  # annotation frames count from 1
    ok, bgr = cap.read()
    assert ok
    return bgr, {k: tuple(v) for k, v in truth[index].items()}


def test_keypoint_model_finds_annotated_landmarks(frame: tuple[np.ndarray, dict[str, tuple[float, float]]]) -> None:
    bgr, truth = frame
    found = CourtKeypointModel(_CFG.keypoint_weights, _CFG, Phase1Config().device).predict(bgr)
    common = set(found) & set(truth)
    assert len(common) >= 4
    distances = [np.hypot(found[k][0] - truth[k][0], found[k][1] - truth[k][1]) for k in common]
    assert np.median(distances) < 0.05 * bgr.shape[1]


def test_line_model_sees_several_line_classes(frame: tuple[np.ndarray, dict[str, tuple[float, float]]]) -> None:
    bgr, _ = frame
    maps = CourtLineModel(_CFG.line_weights, _CFG, Phase1Config().device).maps(bgr)
    classes_seen = int((maps.distance.min(axis=(1, 2)) == 0).sum())
    assert classes_seen >= 3
