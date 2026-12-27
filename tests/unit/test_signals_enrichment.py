"""From what is seen in the frames of a video to its records: court positions, movement and who is close to whom."""

from __future__ import annotations

import numpy as np
import pytest

from playreveal.config import Phase1Config
from playreveal.court.coordinates import CourtCoordinateTransformer, FrameCourt, VideoCourt
from playreveal.court.models import CourtPoint, HomographyMatrix
from playreveal.detection.models import BoundingBox, DetectionClass
from playreveal.export.models import EnrichedTrackRecord, ProximityRecord
from playreveal.signals.enrichment import enrich_video
from playreveal.tracking.models import BALL_TRACK_ID, TrackFrame, TrackSnapshot, TrackState

pytestmark = pytest.mark.unit

FPS = 10.0
CFG = Phase1Config(device="cpu")
_COURT = CourtCoordinateTransformer(HomographyMatrix(matrix=np.diag([0.1, 0.1, 1.0])))  # ten pixels a metre


def _seen(track_id: int, frame: int, x_m: float, y_m: float, cls: DetectionClass = DetectionClass.PLAYER) -> TrackSnapshot:
    """Someone (or the ball) whose feet are at that place of the court."""
    x, y = x_m * 10, y_m * 10
    return TrackSnapshot(track_id=track_id, detection_class=cls, state=TrackState.CONFIRMED, confidence=0.8,
                         bbox=BoundingBox(x_min=x - 2, y_min=y - 9, x_max=x + 2, y_max=y),
                         frame_idx=frame, timestamp_ms=frame * 1000 / FPS)


def _frame(frame: int, *seen: TrackSnapshot) -> TrackFrame:
    return TrackFrame(frame_idx=frame, timestamp_ms=frame * 1000 / FPS, snapshots=list(seen))


def _enriched(frame: TrackFrame, court: FrameCourt | None = _COURT) -> tuple[list[EnrichedTrackRecord], list[ProximityRecord]]:
    """Of a video with that frame alone."""
    return enrich_video([frame], VideoCourt({} if court is None else {frame.frame_idx: court}), fps=FPS, cfg=CFG)


class TestAFrame:
    def test_everyone_seen_gets_a_record_where_they_stand(self) -> None:
        frame = _frame(4, _seen(1, 4, 5.0, 6.0), _seen(2, 4, 29.0, 6.0, DetectionClass.REFEREE),
                       _seen(BALL_TRACK_ID, 4, 7.0, 3.0, DetectionClass.BALL))
        records, _ = _enriched(frame)
        assert [(r.track_id, r.detection_class) for r in records] == [
            (1, DetectionClass.PLAYER), (2, DetectionClass.REFEREE), (BALL_TRACK_ID, DetectionClass.BALL)]
        assert [(r.court_pos.x_m, r.court_pos.y_m) for r in records] == [
            pytest.approx(place) for place in ((5.0, 6.0), (29.0, 6.0), (7.0, 3.0))]
        assert [r.is_in_court for r in records] == [True, False, True]  # the referee is a metre behind the baseline
        assert all((r.frame_idx, r.timestamp_ms, r.confidence, r.track_state) == (4, 400.0, 0.8, TrackState.CONFIRMED)
                   and r.bbox == s.bbox for r, s in zip(records, frame.snapshots, strict=True))

    def test_players_within_reach_of_each_other_are_paired(self) -> None:
        frame = _frame(2, _seen(1, 2, 5.0, 6.0), _seen(2, 2, 8.0, 6.0), _seen(3, 2, 20.0, 6.0),
                       _seen(4, 2, 5.5, 6.0, DetectionClass.REFEREE), _seen(BALL_TRACK_ID, 2, 5.0, 6.5, DetectionClass.BALL))
        _, pairs = _enriched(frame)
        assert [(p.track_id_a, p.track_id_b, p.frame_idx, p.timestamp_ms) for p in pairs] == [(1, 2, 2, 200.0)]
        assert pairs[0].distance_m == pytest.approx(3.0)

    def test_an_empty_frame_gives_nothing(self) -> None:
        assert _enriched(_frame(0)) == ([], []) == enrich_video([], VideoCourt({}), fps=FPS, cfg=CFG)

    def test_without_a_court_nobody_has_a_position_regression(self) -> None:
        """#20. Symptom: everyone stood at (0, 0), the corner of the court, still and on top of each other."""
        records, pairs = _enriched(_frame(0, _seen(1, 0, 5.0, 6.0), _seen(2, 0, 5.5, 6.0)), court=None)
        assert [(r.court_pos, r.velocity_ms, r.heading_deg, r.is_stationary) for r in records] == [(None,) * 4] * 2
        assert all(r.is_in_court for r in records) and pairs == []  # nothing says that they are off the court

    def test_someone_the_court_has_no_place_for_has_no_position(self) -> None:
        class NothingAboveTheHorizon:
            def tracks_to_court(self, snapshots: list[TrackSnapshot]) -> dict[int, CourtPoint]:
                return {s.track_id: CourtPoint(x_m=1.0, y_m=1.0) for s in snapshots if s.track_id != 2}

        records, _ = _enriched(_frame(0, _seen(1, 0, 5.0, 6.0), _seen(2, 0, 5.5, 6.0)), NothingAboveTheHorizon())
        assert [r.court_pos for r in records] == [CourtPoint(x_m=1.0, y_m=1.0), None]


class TestMovement:
    """Of someone who runs at 5 m/s, in a video of two seconds, and is 2 m further on in its second half."""

    @staticmethod
    def _records(court: VideoCourt, *who: object) -> list[EnrichedTrackRecord]:
        track_id, cls = who or (1, DetectionClass.PLAYER)
        frames = [_frame(i, _seen(track_id, i, 5.0 + 0.5 * i + (2.0 if i >= 10 else 0.0), 6.0, cls)) for i in range(20)]
        records, _ = enrich_video(frames, court, fps=FPS, cfg=CFG)
        assert [r.frame_idx for r in records] == list(range(20))
        return records

    def test_it_is_measured_with_what_comes_before_and_after(self) -> None:
        records = self._records(VideoCourt(dict.fromkeys(range(20), _COURT)))
        assert records[0].velocity_ms == records[19].velocity_ms == pytest.approx(5.0)  # and so from the first one
        assert records[10].velocity_ms > 7 and records[0].is_stationary is False and records[0].heading_deg == pytest.approx(0)
        assert records[8].acceleration_ms2 > 1 and records[11].acceleration_ms2 < -1

    def test_nobody_runs_across_a_cut(self) -> None:
        """The same number may be on someone else, and a replay goes back in time: those 2 m are not a sprint."""
        records = self._records(VideoCourt(dict.fromkeys(range(20), _COURT), cuts=frozenset({10})))
        assert [r.velocity_ms for r in records] == pytest.approx([5.0] * 20)

    def test_frames_that_do_not_see_the_court_have_no_positions_and_break_the_run(self) -> None:
        records = self._records(VideoCourt(dict.fromkeys((*range(9), *range(11, 20)), _COURT)))
        assert [r.frame_idx for r in records if r.court_pos is None] == [9, 10]
        assert [r.frame_idx for r in records if r.velocity_ms is None] == [9, 10]
        assert [r.velocity_ms for r in records if r.velocity_ms is not None] == pytest.approx([5.0] * 18)

    def test_a_video_without_a_court_has_records_all_the_same(self) -> None:
        assert [(r.court_pos, r.velocity_ms) for r in self._records(VideoCourt({}))] == [(None, None)] * 20

    def test_that_of_the_ball_waits_until_it_is_known_who_has_it(self) -> None:
        """In the air, how its projection moves on the floor behind it says nothing (#36)."""
        records = self._records(VideoCourt(dict.fromkeys(range(20), _COURT)), BALL_TRACK_ID, DetectionClass.BALL)
        assert all(r.court_pos is not None and r.velocity_ms is None and r.acceleration_ms2 == 0 for r in records)

    def test_the_pairs_of_every_frame_are_kept(self) -> None:
        frames = [_frame(i, _seen(1, i, 5.0, 6.0), _seen(2, i, 6.0, 6.0)) for i in range(3)]
        _, pairs = enrich_video(frames, VideoCourt(dict.fromkeys((0, 2), _COURT)), fps=FPS, cfg=CFG)
        assert [p.frame_idx for p in pairs] == [0, 2]
