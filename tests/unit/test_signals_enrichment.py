"""From who is seen in the frames of a video to its records: where they stand and how they move."""

from __future__ import annotations

from collections.abc import Iterable
from types import SimpleNamespace

import numpy as np
import pytest

from playreveal.config import MotionConfig
from playreveal.court.coordinates import VideoCourt, still_court
from playreveal.court.models import HomographyMatrix
from playreveal.detection.models import DetectionClass
from playreveal.signals.enrichment import enrich_video
from playreveal.tables import BOX, DRAFT
from playreveal.tracking.models import BALL_TRACK_ID
from tests.tables import UNKNOWN, Row, rec, rows, tracks

pytestmark = pytest.mark.unit

FPS = 25.0
_COURT = HomographyMatrix(matrix=np.diag([0.1, 0.1, 1.0]))  # ten pixels a metre


def _seen(track_id: int, frame: int, x_m: float, y_m: float, what: DetectionClass = DetectionClass.PLAYER) -> Row:
    """Someone (or the ball) whose feet are at that place of the court."""
    x, y = x_m * 10, y_m * 10
    return rec(track_id, frame, None, box=(x - 2, y - 9, x + 2, y), detection_class=what)


def _enriched(seen: Iterable[Row], court: VideoCourt, replays: Iterable[range] = ()) -> list[SimpleNamespace]:
    return rows(enrich_video(tracks(seen), court, replays, fps=FPS, cfg=MotionConfig()))


class TestAFrame:
    def test_everyone_seen_gets_a_record_where_they_stand(self) -> None:
        seen = [_seen(1, 4, 5.0, 6.0), _seen(2, 4, 29.0, 6.0, DetectionClass.REFEREE), _seen(-1, 4, 7.0, 3.0, DetectionClass.BALL)]
        found = _enriched(seen, still_court(_COURT, 5))
        assert [r.place for r in found] == [pytest.approx(place) for place in ((5.0, 6.0), (29.0, 6.0), (7.0, 3.0))]
        assert [r.is_in_court for r in found] == [True, False, True]  # the referee is a metre behind the baseline
        kept = ("track_id", "frame_idx", "timestamp_ms", "detection_class", "track_state", *BOX)
        assert [[getattr(r, name) for name in kept] for r in found] == [[row[name] for name in kept] for row in seen]

    def test_without_a_court_nobody_has_a_position_regression(self) -> None:
        """#20. Symptom: everyone stood at (0, 0), the corner of the court, still and on top of each other."""
        found = _enriched([_seen(1, 0, 5.0, 6.0), _seen(2, 0, 5.5, 6.0)], VideoCourt())
        assert all(r.place is None and r.stretch is None and vars(r).items() >= UNKNOWN.items() for r in found)
        assert all(r.is_in_court for r in found)  # nothing says that they are off the court

    def test_someone_the_court_has_no_place_for_has_no_position(self) -> None:
        """They are seen above the horizon."""
        found = _enriched([_seen(1, 0, 5.0, 6.0), _seen(2, 0, 5.5, 6.0)],
                          VideoCourt(np.array([0]), lambda _, feet: np.where(feet[:, :1] > 52, np.nan, feet / 10)))
        assert [r.place for r in found] == [pytest.approx((5.0, 6.0)), None]

    def test_a_video_in_which_nobody_is_seen(self) -> None:
        found = enrich_video(tracks([]), still_court(_COURT, 5), [], fps=FPS, cfg=MotionConfig())
        assert found.is_empty() and found.schema == DRAFT


class TestMovement:
    """Of someone who runs at 5 m/s for two seconds, and is 2 m further on in the last one."""

    @staticmethod
    def _records(court: VideoCourt, track_id: int = 1, what: DetectionClass = DetectionClass.PLAYER) -> list[SimpleNamespace]:
        return _enriched([_seen(track_id, i, 5.0 + 0.2 * i + (2.0 if i >= 25 else 0.0), 6.0, what) for i in range(50)], court)

    def test_it_is_measured_with_what_comes_before_and_after(self) -> None:
        found = self._records(still_court(_COURT, 50))
        assert found[0].velocity_ms == pytest.approx(5.0) == found[49].velocity_ms  # and so from the first one
        assert found[25].velocity_ms > 7 and found[0].is_stationary is False and found[0].heading_deg == pytest.approx(0)

    def test_nobody_runs_across_a_cut(self) -> None:
        """The same number may be on someone else, and a replay goes back in time: those 2 m are not a sprint."""
        found = self._records(still_court(_COURT, 50, frozenset({25})))
        assert [r.velocity_ms for r in found] == pytest.approx([5.0] * 50, abs=1e-4)

    def test_frames_that_do_not_see_the_court_have_no_positions_and_break_the_run(self) -> None:
        found = self._records(still_court(_COURT, 50).without([range(23, 27)]))
        for unknown in ("place", "velocity_ms", "stretch"):
            assert [r.frame_idx for r in found if getattr(r, unknown) is None] == [23, 24, 25, 26], unknown
        assert [r.velocity_ms for r in found if r.velocity_ms is not None] == pytest.approx([5.0] * 46, abs=1e-4)

    def test_that_of_the_ball_waits_until_it_is_known_who_has_it(self) -> None:
        """In the air, how its projection moves on the floor behind it says nothing (#36)."""
        found = self._records(still_court(_COURT, 50), BALL_TRACK_ID, DetectionClass.BALL)
        assert all(r.place is not None and vars(r).items() >= UNKNOWN.items() for r in found)
        assert not any(r.ball_in_flight or r.interpolated or r.holder for r in found)


def test_what_is_seen_in_a_replay_is_marked() -> None:
    """It has already happened (#19)."""
    found = _enriched([_seen(1, i, 5.0, 6.0) for i in range(12)], VideoCourt(), [range(2, 4), range(8, 9)])
    assert [r.frame_idx for r in found if r.in_replay] == [2, 3, 8]
