"""Smoke test (#60): several frames at once and in half precision, the real detector finds what it does one by one in full.

Needs an NVIDIA GPU, the weights of the default detector (docs/OPERATIONS.md) and the bench clip domusa-caceres-1
(data/bench, outside git).
"""

from __future__ import annotations

from contextlib import nullcontext
from itertools import islice

import numpy as np
import pytest
import supervision as sv
import torch

from playreveal.config import Phase1Config
from playreveal.detection import rfdetr_detector
from playreveal.detection.factory import build_detector, detector_weights
from playreveal.detection.models import DetectionBatch, DetectionClass
from playreveal.ingestion.preprocessor import ProcessedFrame
from playreveal.ingestion.video_reader import VideoReader
from playreveal.utils.iteration import in_batches

_CFG = Phase1Config()
_VIDEO = _CFG.bench_dir / "clips" / "domusa-caceres-1.mp4"
_FRAMES = 160
# Measured here: 9 of 2,231 found only one of the two ways, eight of them less than 0.02 above the threshold and the
# other, a second box over players close together, 0.07. Over 384 frames of a whole match, 17 of 5,282, all below 0.05.
_ONLY_ONE_WAY, _BARELY = 0.01, 0.1
_MOVED_PX = 1.0  # the hundredth that moves the most: 0.62 px here

pytestmark = [
    pytest.mark.smoke,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="no NVIDIA GPU"),
    pytest.mark.skipif(not all(path.is_file() for path in detector_weights(_CFG)), reason="weights not found"),
    pytest.mark.skipif(not _VIDEO.is_file(), reason=f"bench clip not found: {_VIDEO}"),
]


def _boxes(batch: DetectionBatch, what: DetectionClass) -> tuple[np.ndarray, np.ndarray]:
    those = [d for d in batch.detections if d.detection_class is what]
    corners = [[d.bbox.x_min, d.bbox.y_min, d.bbox.x_max, d.bbox.y_max] for d in those]
    return np.array(corners).reshape(-1, 4), np.array([d.confidence for d in those])


def test_the_detections_are_the_same(monkeypatch: pytest.MonkeyPatch) -> None:
    frames = [ProcessedFrame(frame) for frame in islice(VideoReader(_VIDEO).frames(), _FRAMES)]
    detector = build_detector(_CFG)
    detector.load()
    with monkeypatch.context() as full:
        full.setattr(rfdetr_detector, "_half_precision", lambda _device: nullcontext())
        expected = [detector.detect(frame) for frame in frames]
    found = [batch for some in in_batches(frames, _CFG.detection_batch_size) for batch in detector.detect_batch(some)]
    assert detector.failures.failed == 0 and len(found) == _FRAMES

    moved, alone = [], []
    for one, other in ((a, b) for a, b in zip(expected, found, strict=True)):
        for what in (DetectionClass.PLAYER, DetectionClass.BALL):
            (before, sure), (after, sure_now) = _boxes(one, what), _boxes(other, what)
            pairs = np.argwhere(sv.box_iou_batch(before, after) > 0.8) if len(before) and len(after) else np.empty((0, 2), int)
            moved += np.abs(before[pairs[:, 0]] - after[pairs[:, 1]]).max(axis=1).tolist()
            alone += [*np.delete(sure, pairs[:, 0]), *np.delete(sure_now, pairs[:, 1])]
    print(f"{len(moved)} detections in both, {len(alone)} in one of them; p99 of what they move, {np.percentile(moved, 99):.2f} px")
    assert len(moved) > 10 * _FRAMES and np.percentile(moved, 99) < _MOVED_PX
    assert len(alone) <= _ONLY_ONE_WAY * len(moved)
    assert max(alone, default=0.0) < _CFG.confidence_threshold + _BARELY
