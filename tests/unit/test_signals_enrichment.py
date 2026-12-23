"""From what is seen in a frame to its records: court positions, movement and who is close to whom."""

from __future__ import annotations

import numpy as np
import pytest

from playreveal.court.coordinates import CourtCoordinateTransformer
from playreveal.court.models import HomographyMatrix
from playreveal.detection.models import BoundingBox, DetectionClass
from playreveal.signals.derivator import SignalDerivator
from playreveal.signals.enrichment import enrich
from playreveal.tracking.models import BALL_TRACK_ID, TrackFrame, TrackSnapshot, TrackState

pytestmark = pytest.mark.unit

FPS = 10.0
_COURT = CourtCoordinateTransformer(HomographyMatrix(matrix=np.diag([0.1, 0.1, 1.0])))  # ten pixels a metre


def _seen(track_id: int, frame: int, x_m: float, y_m: float, cls: DetectionClass = DetectionClass.PLAYER) -> TrackSnapshot:
    """Someone (or the ball) whose feet are at that place of the court."""
    x, y = x_m * 10, y_m * 10
    return TrackSnapshot(track_id=track_id, detection_class=cls, state=TrackState.CONFIRMED, confidence=0.8,
                         bbox=BoundingBox(x_min=x - 2, y_min=y - 9, x_max=x + 2, y_max=y),
                         frame_idx=frame, timestamp_ms=frame * 1000 / FPS)


def _frame(frame: int, *seen: TrackSnapshot) -> TrackFrame:
    return TrackFrame(frame_idx=frame, timestamp_ms=frame * 1000 / FPS, snapshots=list(seen))


class TestEnrich:
    def test_everyone_seen_gets_a_record_where_they_stand(self) -> None:
        frame = _frame(4, _seen(1, 4, 5.0, 6.0), _seen(2, 4, 29.0, 6.0, DetectionClass.REFEREE),
                       _seen(BALL_TRACK_ID, 4, 7.0, 3.0, DetectionClass.BALL))
        records, _ = enrich(frame, _COURT, SignalDerivator(FPS), 4.0)
        assert [(r.track_id, r.detection_class) for r in records] == [
            (1, DetectionClass.PLAYER), (2, DetectionClass.REFEREE), (BALL_TRACK_ID, DetectionClass.BALL)]
        assert [(r.court_pos.x_m, r.court_pos.y_m) for r in records] == [
            pytest.approx(place) for place in ((5.0, 6.0), (29.0, 6.0), (7.0, 3.0))]
        assert [r.is_in_court for r in records] == [True, False, True]  # the referee is a metre behind the baseline
        assert all((r.frame_idx, r.timestamp_ms, r.confidence, r.track_state) == (4, 400.0, 0.8, TrackState.CONFIRMED)
                   and r.bbox == s.bbox for r, s in zip(records, frame.snapshots, strict=True))

    def test_speed_comes_from_the_frames_before(self) -> None:
        derivator = SignalDerivator(FPS)
        first, _ = enrich(_frame(0, _seen(1, 0, 5.0, 6.0)), _COURT, derivator, 4.0)
        second, _ = enrich(_frame(1, _seen(1, 1, 5.3, 6.4)), _COURT, derivator, 4.0)
        assert first[0].velocity_ms is None and second[0].velocity_ms == pytest.approx(5.0)

    def test_players_within_reach_of_each_other_are_paired(self) -> None:
        frame = _frame(2, _seen(1, 2, 5.0, 6.0), _seen(2, 2, 8.0, 6.0), _seen(3, 2, 20.0, 6.0),
                       _seen(4, 2, 5.5, 6.0, DetectionClass.REFEREE), _seen(BALL_TRACK_ID, 2, 5.0, 6.5, DetectionClass.BALL))
        _, pairs = enrich(frame, _COURT, SignalDerivator(FPS), 4.0)
        assert [(p.track_id_a, p.track_id_b, p.frame_idx, p.timestamp_ms) for p in pairs] == [(1, 2, 2, 200.0)]
        assert pairs[0].distance_m == pytest.approx(3.0)

    def test_an_empty_frame_gives_nothing(self) -> None:
        assert enrich(_frame(0), _COURT, SignalDerivator(FPS), 4.0) == ([], [])
