"""The ball between two detections (playreveal/tracking/ball_interpolation.py, #104): a guess, marked as one."""

from __future__ import annotations

from collections.abc import Iterable
from types import SimpleNamespace

import pytest
from polars.testing import assert_frame_equal

from playreveal.config import MotionConfig, Phase1Config
from playreveal.court.models import COURT_WIDTH_M
from playreveal.tracking.ball_interpolation import interpolate_ball
from tests.tables import UNKNOWN, Row, ball, draft, rec, rows

pytestmark = pytest.mark.unit

CFG = Phase1Config()


def _guesses(seen: Iterable[Row], fps: float = 25.0, cfg: Phase1Config = CFG) -> list[SimpleNamespace]:
    """Those of the ball that nobody saw."""
    records = draft(seen)
    found = interpolate_ball(records, fps=fps, cfg=cfg)
    assert_frame_equal(found[: records.height], records)  # what was seen stays as it was
    added = rows(found[records.height :])
    assert all((r.track_id, r.detection_class, r.track_state, r.interpolated) == (-1, "BALL", "CONFIRMED", True) for r in added)
    return added


class TestWhenThereIsOne:
    def test_its_box_goes_straight_from_one_detection_to_the_other_regression(self) -> None:
        """Symptom: 39 synthetic balls all carrying the anchor's frozen box, indistinguishable from detections."""
        ends = [ball(0, (110, 110), (3.0, 3.0), holder=1), ball(40, (190, 150), (7.0, 3.0), holder=2)]
        guesses = _guesses([*(rec(1, f) for f in range(41)), *ends])
        assert [r.frame_idx for r in guesses] == list(range(1, 40))
        assert all((r.x_min, r.y_min, r.x_max, r.y_max) == pytest.approx((x := 100 + 2 * f, y := 100 + f, x + 20, y + 20))
                   for f, r in enumerate(guesses, start=1))

    def test_it_carries_the_instant_of_its_frame_regression(self) -> None:
        """Symptom: its instant was frame / fps, so in a broadcast whose first frame lasts 0.4 s the guess came
        before the ball it follows (#197)."""
        late = {f: 389.0 + 40.0 * f for f in range(20)}
        people = [rec(1, f, timestamp_ms=late[f]) for f in range(20)]
        ends = [ball(f, (110, 110), holder=1, timestamp_ms=late[f]) for f in (10, 14)]
        assert [r.timestamp_ms for r in _guesses([*people, *ends])] == [late[f] for f in (11, 12, 13)]

    def test_nothing_is_said_of_the_frames_in_which_nobody_is_seen(self) -> None:
        people = [rec(1, f) for f in range(11) if f not in (4, 5)]
        assert [r.frame_idx for r in _guesses([*people, ball(0, (110, 110), holder=1), ball(10, (110, 110), holder=1)])] == [
            1, 2, 3, 6, 7, 8, 9]

    @pytest.mark.parametrize("ends", [
        pytest.param([], id="no ball at all"),
        pytest.param([ball(10, (110, 110))], id="a single one"),
        pytest.param([ball(10, (110, 110)), ball(11, (110, 110))], id="nothing in between"),
        pytest.param([ball(10, (110, 110)), ball(40, (110, 110), None, ball_in_flight=True)], id="in the air at one end"),
        pytest.param([ball(10, (110, 110)), ball(20, (900, 50), None, ball_in_flight=True), ball(30, (110, 110))], id="and in the middle"),
        pytest.param([ball(10, (110, 110), (0.0, 0.0)), ball(20, (110, 110), (28.0, 0.0))], id="faster than any ball"),
        pytest.param([ball(10, (110, 110)), ball(20, (110, 110), stretch=1)], id="in another shot"),  # (#20)
        pytest.param([ball(f, (110, 110), None, stretch=None) for f in (10, 20)], id="without a court"),
    ])
    def test_there_is_none(self, ends: list[Row]) -> None:
        """On the floor there is nowhere to roll from or to. Without homography every place was (0, 0): the speed check
        always passed and any gap was filled."""
        assert _guesses([*(rec(1, f) for f in range(50)), *ends]) == []

    @pytest.mark.parametrize(("fps", "gap", "filled"), [
        (10.0, 24, True), (10.0, 25, False), (25.0, 60, True), (25.0, 61, False), (50.0, 120, True), (50.0, 121, False),
        (24.0, 57, True), (24.0, 58, False),  # review of #143: round(2.4 * 24) = 58 frames let a 2.417 s gap through
    ])
    def test_the_limit_is_in_seconds_and_never_rounds_up_regression(self, fps: float, gap: int, filled: bool) -> None:
        ends = [ball(f, (110, 110), holder=1) for f in (0, gap)]
        assert bool(_guesses([*(rec(1, f) for f in range(gap + 1)), *ends], fps)) is filled


def _running(frame: int) -> dict[str, object]:
    """A player who steps off the court and comes back: another place and another movement in every frame."""
    x, y = 10.0 + frame / 5, COURT_WIDTH_M + 0.1 - ((frame - 15) / 10) ** 2
    return rec(1, frame, (x, y), velocity_ms=4.0 + frame / 10, acceleration_ms2=2.5 - frame / 10, heading_deg=60.0 - 4 * frame,
               is_stationary=False, is_in_court=y <= COURT_WIDTH_M)


def _how(record: SimpleNamespace) -> tuple[object, ...]:
    return tuple(getattr(record, name) for name in UNKNOWN)


class TestWhereItIsAndHowItMoves:
    """#206. Symptoms: whatever the ball did, the guess had heading 0, was moving and was on the court; and while nobody
    saw it in the hands of the same player, it went straight at the speed of a jump of his box, up to 10 m/s."""

    @staticmethod
    def _between(people: list[Row], then: int = 1, cfg: Phase1Config = CFG) -> list[SimpleNamespace]:
        """From frame 9, in the hands of player 1, to frame 20, in those of player *then*: where they stand."""
        there = {(row["track_id"], row["frame_idx"]): (row["court_x_m"], row["court_y_m"]) for row in people}
        guesses = _guesses([*people, *(ball(f, (130, 200), there[who, f], holder=who) for f, who in ((9, 1), (20, then)))], cfg=cfg)
        assert [r.frame_idx for r in guesses] == list(range(10, 20))
        return guesses

    def test_in_the_same_hands_it_is_with_him_and_moves_like_him_regression(self) -> None:
        him = [_running(f) for f in range(30)]
        expected = rows(draft(him[10:20]))
        assert {r.is_in_court for r in expected} == {True, False}
        assert [(r.place, r.is_in_court, _how(r)) for r in self._between(him)] == [
            (r.place, r.is_in_court, _how(r)) for r in expected]

    def test_where_he_has_no_place_either_nobody_knows_how_it_moves(self) -> None:
        """A movement nobody measured is null (#144). The place is on the way between the two detections."""
        hidden, beyond_the_horizon = 14, 15
        him = {f: _running(f) for f in range(30) if f != hidden}
        him[beyond_the_horizon] |= {"court_x_m": None, "court_y_m": None, **UNKNOWN}
        watching = [rec(2, f, (20.0, 5.0)) for f in range(30)]
        for guess in self._between([*him.values(), *watching]):
            f = guess.frame_idx
            assert guess.place[0] == pytest.approx(10.0 + f / 5)
            [his] = rows(draft([_running(f)]))
            assert _how(guess) == (tuple(UNKNOWN.values()) if f in (hidden, beyond_the_horizon) else _how(his))

    @staticmethod
    def _two(place: tuple[float, float]) -> list[Row]:
        """Two players standing still, the second one at *place*."""
        return [row for f in range(30) for row in (rec(1, f, (10.0, 5.0)), rec(2, f, place))]

    @pytest.mark.parametrize(("place", "metres", "heading", "still", "outside"), [
        pytest.param((13.0, 9.0), 5.0, 53.13, False, 0, id="across the court"),
        pytest.param((10.0, 5.1), 0.1, 90.0, True, 0, id="handed over"),
        pytest.param((10.0, -3.0), 8.0, -90.0, False, 4, id="off the court"),
    ])
    def test_from_one_player_to_another_it_goes_straight_regression(
        self, place: tuple[float, float], metres: float, heading: float, still: bool, outside: int,
    ) -> None:
        guesses = self._between(self._two(place), then=2)
        assert [r.velocity_ms for r in guesses] == pytest.approx([metres / 0.44] * 10)
        assert [r.heading_deg for r in guesses] == pytest.approx([heading] * 10, abs=0.01)
        assert all(r.is_stationary is still and r.acceleration_ms2 == 0.0 for r in guesses)
        assert [r.is_in_court for r in guesses] == [True] * (10 - outside) + [False] * outside

    @pytest.mark.parametrize(("stationary_ms", "still"), [(0.23, True), (0.22, False)])
    def test_how_slow_is_standing_still_is_set_in_the_configuration(self, stationary_ms: float, still: bool) -> None:
        """Ten centimetres in 0.44 s are 0.227 m/s."""
        cfg = CFG.model_copy(update={"motion": MotionConfig(stationary_ms=stationary_ms)})
        assert all(r.is_stationary is still for r in self._between(self._two((10.0, 5.1)), then=2, cfg=cfg))
