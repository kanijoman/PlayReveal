"""What is left of the records once they are cleaned (playreveal/tracking/cleaning.py)."""

from __future__ import annotations

import pytest
from polars.testing import assert_frame_equal

from playreveal.config import BallContactConfig, Phase1Config
from playreveal.detection.models import DetectionClass
from playreveal.tracking.cleaning import clean_records, filter_short_tracks
from playreveal.tracking.models import BALL_TRACK_ID
from tests.tables import Row, ball, draft, rec, rows

pytestmark = pytest.mark.unit

_CFG = Phase1Config(min_track_frames=1, ball_contact=BallContactConfig(min_contact_s=0.5))
_FPS = 10.0


def _track(track_id: int, frames: range, **fields: object) -> list[Row]:
    return [rec(track_id, f, **fields) for f in frames]


class TestShortTracks:
    """DETECT-02: those seen in very few frames are nearly always noise: a reflection, someone who walks past the camera."""

    @pytest.mark.parametrize(("least", "left"), [(10, {1}), (5, {1, 2}), (0, {1, 2, 3})])
    def test_who_is_seen_in_too_few_frames_is_nobody(self, least: int, left: set[int]) -> None:
        records = draft([*_track(1, range(15)), *_track(2, range(5)), *_track(3, range(2))])
        found = filter_short_tracks(records, least)
        assert_frame_equal(found, records.filter(records["track_id"].is_in(left)))  # and the others stay as they were

    @pytest.mark.parametrize("who", [7, BALL_TRACK_ID])
    @pytest.mark.parametrize(("live", "again", "left"), [
        (4, 219, (0, 219)),  # someone in adareva-sevilla-1
        (5, 5, (0, 0)),
        (67, 6, (67, 0)),
        (10, 10, (10, 10)),
    ])
    def test_a_replay_does_not_make_one_longer_regression(self, who: int, live: int, again: int, left: tuple[int, int]) -> None:
        """Symptom (#19): what is seen for fewer frames than anybody is stayed in the live play, and counted, if the same
        number went on in the replay that came next. That of the ball always does."""
        seen = [*_track(who, range(live)), *_track(who, range(live, live + again), in_replay=True)]
        found = rows(filter_short_tracks(draft(seen), 10))
        assert (sum(not r.in_replay for r in found), sum(r.in_replay for r in found)) == left


class TestClean:
    def test_the_ball_is_resolved_and_its_gaps_filled_in_the_order_of_the_frames(self) -> None:
        in_his_hands = [ball(f, (130, 200)) for f in range(30) if not 10 <= f < 15]
        found = rows(clean_records(draft([*_track(1, range(30)), *in_his_hands]), fps=_FPS, cfg=_CFG))
        assert [(r.frame_idx, r.track_id) for r in found] == [(f, who) for f in range(30) for who in (1, BALL_TRACK_ID)]
        assert [r.frame_idx for r in found if r.interpolated] == [10, 11, 12, 13, 14]
        assert all(r.place == (5.0, 5.0) for r in found)

    def test_without_a_court_nothing_is_known_of_who_has_it_nor_of_who_plays(self) -> None:
        nowhere = {"place": None, "stretch": None}
        seen = [row for f in range(30) for row in (rec(1, f, **nowhere), rec(2, f, **nowhere), ball(f, (600, 50), **nowhere))]
        assert_frame_equal(clean_records(draft(seen), fps=_FPS, cfg=_CFG), draft(seen))

    @pytest.mark.parametrize(("drop", "left"), [(True, {1, 3}), (False, {1, 2, 3})])
    def test_so_does_who_is_neither_a_player_nor_a_referee(self, drop: bool, left: set[int]) -> None:
        """#70: a coach at the sideline is closer to the court than the player who takes a throw-in."""
        seen = draft([*_track(1, range(30)), *_track(2, range(30), detection_class=DetectionClass.OTHER),
                      *_track(3, range(30), detection_class=DetectionClass.REFEREE)])
        cfg = _CFG.model_copy(update={"drop_out_of_play": drop})
        assert set(clean_records(seen, fps=_FPS, cfg=cfg)["track_id"]) == left

    @pytest.mark.parametrize(("drop", "left"), [(True, {1}), (False, {1, 2})])
    def test_who_is_out_of_play_goes_unless_it_is_asked_not_to(self, drop: bool, left: set[int]) -> None:
        seen = draft([*_track(1, range(30)), *_track(2, range(30), place=(-8.0, 7.0))])
        cfg = _CFG.model_copy(update={"drop_out_of_play": drop})
        assert set(clean_records(seen, fps=_FPS, cfg=cfg)["track_id"]) == left
