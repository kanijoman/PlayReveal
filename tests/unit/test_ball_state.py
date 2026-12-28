"""Ball in hand vs in flight (playreveal/tracking/ball_state.py, #36)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from polars.testing import assert_frame_equal

from playreveal.config import BallContactConfig
from playreveal.tracking.ball_state import resolve_ball_contact
from tests.tables import UNKNOWN, Row, ball, draft, rec, rows

pytestmark = pytest.mark.unit

FPS = 10.0
CFG = BallContactConfig(min_contact_s=0.5, gap_s=0.2, margin_frac=0.1)  # 5 frames, gap of 2 frames
_IN_HIS_HANDS = (130.0, 200.0)  # px, of the player of the box that `rec` gives


def _player(frames: range, place: tuple[float, float] | None = (10.0, 5.0), **fields: object) -> list[Row]:
    return [rec(1, f, place, **fields) for f in frames]


def _resolved(seen: list[Row], fps: float = FPS, config: BallContactConfig = CFG) -> list[SimpleNamespace]:
    return [r for r in rows(resolve_ball_contact(draft(seen), fps=fps, config=config)) if r.track_id == -1]


class TestWhoHasIt:
    def test_in_the_hands_of_someone_it_is_where_they_stand(self) -> None:
        """A ball at the hip is at the player's floor position, not where its pixel hits the floor."""
        found = _resolved([*_player(range(10)), *(ball(f, _IN_HIS_HANDS) for f in range(10))])
        assert all((r.ball_in_flight, r.holder, r.place) == (False, 1, (10.0, 5.0)) for r in found)

    def test_away_from_everyone_it_is_in_flight_and_nothing_of_its_floor_projection_is_left_regression(self) -> None:
        """#20. Symptom: a ball in the air kept its projection on the floor as its position, and a speed of 0,
        a measurement (#144), pulled the mean speed of the ball down in the report."""
        balls = [ball(f, (600 + 20 * f, 50), (-20.0, 2.0 + 5 * f), velocity_ms=50.0, is_in_court=False) for f in range(10)]
        found = _resolved([*_player(range(10)), *balls])
        assert all(r.ball_in_flight and r.is_in_court and r.place is None and r.holder is None for r in found)
        assert all(vars(r).items() >= UNKNOWN.items() for r in found)

    def test_in_the_hands_of_someone_nobody_can_place_it_has_no_place_either(self) -> None:
        nowhere = _player(range(5), None, **UNKNOWN)
        found = _resolved([*nowhere, *_player(range(5, 10)), *(ball(f, _IN_HIS_HANDS) for f in range(10))])
        assert not any(r.ball_in_flight for r in found)
        assert [r.place for r in found] == [None] * 5 + [(10.0, 5.0)] * 5
        assert [r.velocity_ms for r in found] == [None] * 5 + [0.0] * 5

    def test_crossing_the_box_of_a_player_is_not_being_held(self) -> None:
        """A pass in front of a defender overlaps his box for a few frames only."""
        across = {**{f: 300 - 40 * f for f in range(2)}, 2: 130, 3: 130, **{f: 130 - 40 * (f - 3) for f in range(4, 8)}}
        found = _resolved([*_player(range(8)), *(ball(f, (x, 150)) for f, x in across.items())])
        assert all(r.ball_in_flight for r in found)

    def test_a_moment_hidden_by_the_hands_does_not_end_it(self) -> None:
        found = _resolved([*_player(range(8)), *(ball(f, _IN_HIS_HANDS) for f in (0, 1, 3, 4, 6, 7))])
        assert not any(r.ball_in_flight for r in found)

    def test_of_two_players_in_front_of_each_other_it_is_of_the_nearest(self) -> None:
        other = [rec(2, f, (11.0, 5.0), box=(110.0, 100.0, 170.0, 280.0)) for f in range(10)]
        balls = [ball(f, (164, 200)) for f in range(10)]  # closer to the middle of the second one
        assert all(r.holder == 2 and r.place == (11.0, 5.0) for r in _resolved([*_player(range(10)), *other, *balls]))

    @pytest.mark.parametrize("seen", [[], _player(range(5))])
    def test_without_a_ball_nothing_changes(self, seen: list[Row]) -> None:
        assert_frame_equal(resolve_ball_contact(draft(seen), fps=FPS, config=CFG), draft(seen))


class TestAcrossACut:
    """#20: a shot ends and another one of the same court begins. The ball does not go from one to the other."""

    @pytest.mark.parametrize(("cut", "held"), [(None, True), (3, False)])
    def test_a_contact_does_not_last_from_one_shot_to_the_next(self, cut: int | None, held: bool) -> None:
        """Three frames in his hands on each side of the cut: five in a row are a contact, three are not."""
        shot = [0 if cut is None or f < cut else 1 for f in range(6)]
        seen = [row for f in range(6) for row in (rec(1, f, stretch=shot[f]), ball(f, _IN_HIS_HANDS, stretch=shot[f]))]
        assert all(r.ball_in_flight is not held for r in _resolved(seen))

    def test_the_frames_without_a_court_are_left_as_they_are(self) -> None:
        """Nobody has a place there: neither has the ball, and it says nothing of who has it."""
        away = [ball(f, (600, 50), (20.0, 2.0) if f < 5 else None, stretch=0 if f < 5 else None) for f in range(10)]
        found = _resolved([*_player(range(10)), *away])
        assert [r.ball_in_flight for r in found] == [True] * 5 + [False] * 5
        assert found[5:] == rows(draft(away[5:]))

    def test_everything_stays_in_its_order(self) -> None:
        seen = draft([row for f in range(12) for row in (*_player(range(f, f + 1)), ball(f, (130 + 60 * (f % 3), 200)))])
        found = resolve_ball_contact(seen, fps=FPS, config=CFG)
        assert_frame_equal(found.select("frame_idx", "track_id"), seen.select("frame_idx", "track_id"))


class TestItMovesLikeItsHolder:
    """Review of #86 and #194. Symptoms: the first record after a change of holder got the distance between the two as
    speed; stationary, heading and in-court were those of the discarded floor projection; and dribbling, a ball whose
    speed was measured apart from that of its holder jumped with his box."""

    def test_it_takes_all_of_his_movement_with_the_place(self) -> None:
        his = {"velocity_ms": 4.25, "acceleration_ms2": -1.5, "heading_deg": 100.0, "is_stationary": False, "is_in_court": True}
        him = [rec(1, f, (10.0 + 0.5 * f, 5.0), **his) for f in range(10)]
        projected = {"heading_deg": 7.0, "is_stationary": True, "is_in_court": False}  # on the floor behind him
        found = _resolved([*him, *(ball(f, _IN_HIS_HANDS, (-9.0, 5.0), velocity_ms=99.0, **projected) for f in range(10))])
        assert [r.place for r in found] == [(10.0 + 0.5 * f, 5.0) for f in range(10)]
        assert all(vars(r).items() >= his.items() for r in found)

    def test_from_one_player_to_another_there_is_no_sprint(self) -> None:
        first = _player(range(10), velocity_ms=1.0)
        second = [rec(2, f, (12.0, 5.0), box=(400.0, 100.0, 460.0, 280.0), velocity_ms=3.0) for f in range(10)]
        balls = [ball(f, (130 if f < 5 else 430, 200)) for f in range(10)]
        assert [r.velocity_ms for r in _resolved([*first, *second, *balls])] == [1.0] * 5 + [3.0] * 5


class TestLimits:
    """Review of #86. Symptom: the limits in frames were rounded the loose way."""

    @pytest.mark.parametrize(("fps", "seen", "held"), [
        # 24 fps: 0.3 s is 7.2 frames (needs 8) and 0.2 s is 4.8 (at most 4 apart)
        pytest.param(24.0, range(7), False, id="too short"),
        pytest.param(24.0, range(8), True, id="long enough"),
        pytest.param(24.0, (0, 1, 2, 3, 4, 10, 11, 12, 13, 14), False, id="two short ones"),
        pytest.param(10.0, range(3), True, id="0.3 * 10 is 3.0000000000000004, not 4"),
    ])
    def test_they_are_never_looser_than_the_configured_seconds(self, fps: float, seen: range, held: bool) -> None:
        cfg = BallContactConfig(min_contact_s=0.3, gap_s=0.2, margin_frac=0.1)
        found = _resolved([*_player(range(15)), *(ball(f, _IN_HIS_HANDS) for f in seen)], fps, cfg)
        assert all(r.ball_in_flight is not held for r in found)


def test_ball_contact_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    import playreveal.config as config

    monkeypatch.setattr(config, "_default_config", None)
    monkeypatch.setenv("PLAYREVEAL_BALL_MIN_CONTACT_S", "0.5")
    monkeypatch.setenv("PLAYREVEAL_BALL_GAP_S", "0.1")
    monkeypatch.setenv("PLAYREVEAL_BALL_MARGIN_FRAC", "0.2")
    try:
        cfg = config.get_config().ball_contact
        assert (cfg.min_contact_s, cfg.gap_s, cfg.margin_frac) == (0.5, 0.1, 0.2)
    finally:
        config._default_config = None
