"""What a frame holds once the detector and the tracker are done with it (playreveal/tracking/models.py)."""

from __future__ import annotations

import pytest

from playreveal.detection.models import BoundingBox, Detection, DetectionBatch, DetectionClass
from playreveal.tracking.models import BALL_TRACK_ID, TrackFrame, TrackSnapshot, TrackState

pytestmark = pytest.mark.unit

_BOX = BoundingBox(x_min=600.0, y_min=300.0, x_max=630.0, y_max=330.0)


def _ball(confidence: float, x: float = 600.0) -> Detection:
    return Detection(frame_idx=3, timestamp_ms=120.0, bbox=BoundingBox(x_min=x, y_min=300.0, x_max=x + 30, y_max=330.0),
                     detection_class=DetectionClass.BALL, confidence=confidence)


def _frame() -> TrackFrame:
    player = TrackSnapshot(track_id=7, detection_class=DetectionClass.PLAYER, state=TrackState.CONFIRMED, bbox=_BOX,
                           confidence=0.9, frame_idx=3, timestamp_ms=120.0)
    return TrackFrame(frame_idx=3, timestamp_ms=120.0, snapshots=[player])


class TestWithBall:
    def test_the_best_ball_of_the_frame_joins_the_tracked_people(self) -> None:
        batch = DetectionBatch(frame_idx=3, timestamp_ms=120.0, detections=[_ball(0.3, x=10.0), _ball(0.6)])
        frame = _frame()
        seen = frame.with_ball(batch.ball())
        assert [s.track_id for s in seen.snapshots] == [7, BALL_TRACK_ID]
        ball = seen.snapshots[-1]
        assert (ball.bbox, ball.confidence, ball.frame_idx, ball.timestamp_ms) == (_BOX, 0.6, 3, 120.0)
        assert ball.detection_class == DetectionClass.BALL
        assert ball.state == TrackState.CONFIRMED  # seen, not a track that has to earn it
        assert len(frame.snapshots) == 1  # the frame of the tracker is left as it was

    def test_a_frame_without_ball_stays_as_it_is(self) -> None:
        assert _frame().with_ball(None) == _frame()
