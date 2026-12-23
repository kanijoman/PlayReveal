"""Smoke test (#173): the real court line model sees the lines of an annotated bench frame.

Needs the weights (models/court_lines.pt; docs/OPERATIONS.md) and the bench clip domusa-caceres-1
(data/bench, outside git).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from playreveal.config import CourtModelsConfig, Phase1Config
from playreveal.court.court_models import CourtLineModel

_CFG = CourtModelsConfig()
_CLIP = "domusa-caceres-1"
_ANNOTATIONS = Path("data/bench/annotations") / _CLIP / "keypoints.json"

pytestmark = [
    pytest.mark.smoke,
    pytest.mark.skipif(not _CFG.line_weights.is_file(), reason="court model weights not found"),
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


def test_the_annotated_landmarks_are_on_the_lines_that_the_model_sees(
    frame: tuple[np.ndarray, dict[str, tuple[float, float]]]
) -> None:
    import cv2

    bgr, truth = frame
    labels = CourtLineModel(_CFG.line_weights, _CFG, Phase1Config().device).labels(bgr)
    assert len(np.unique(labels)) - 1 >= 3  # classes of line
    away = cv2.distanceTransform((labels == 0).astype(np.uint8), cv2.DIST_L2, 5)
    zoom = labels.shape[1] / bgr.shape[1]
    distances = [away[int(v * zoom), int(u * zoom)] for u, v in truth.values()]
    assert np.median(distances) < 0.005 * labels.shape[1]
