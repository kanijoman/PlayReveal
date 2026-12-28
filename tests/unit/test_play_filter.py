"""Who is in play and who is not (playreveal/tracking/play_filter.py, #70)."""

from __future__ import annotations

import pytest
from polars.testing import assert_frame_equal

from playreveal.config import PlayFilterConfig
from playreveal.tracking.play_filter import filter_in_play
from tests.tables import Row, ball, draft, rec

pytestmark = pytest.mark.unit

FPS = 10.0
CFG = PlayFilterConfig(margin_m=2.0, window_s=3.0, enter_fraction=0.6, exit_fraction=0.3)


def _track(track_id: int, xs: list[float], y: float = 7.0, first: int = 0) -> list[Row]:
    return [rec(track_id, first + i, (x, y)) for i, x in enumerate(xs)]


def _kept(records: list[Row], track_id: int = 1) -> list[int]:
    """The frames in which they are still there."""
    found = filter_in_play(draft(records), fps=FPS, config=CFG)
    return [frame for who, frame in found.select("track_id", "frame_idx").rows() if who == track_id]


class TestWhoIsInPlay:
    @pytest.mark.parametrize(("x", "y", "kept"), [
        (10.0, 7.0, True),
        (-1.0, 7.0, True),    # one metre behind the baseline: within the margin
        (-5.0, 7.0, False),   # bench / crowd
        (10.0, 19.0, False),  # public beside the sideline
        (29.5, 7.0, True),    # the margin also applies at the far baseline
    ])
    def test_only_people_within_the_margin_of_the_court_stay(self, x: float, y: float, kept: bool) -> None:
        assert _kept(_track(1, [x] * 100, y=y)) == (list(range(100)) if kept else [])

    def test_a_short_run_outside_does_not_expel_a_player_in_play(self) -> None:
        """Throw-in or a chase after the ball: 1 s outside in the middle of 10 s of play."""
        assert _kept(_track(1, [10.0] * 40 + [-6.0] * 10 + [10.0] * 50)) == list(range(100))

    def test_a_sustained_exit_expels_those_frames_only(self) -> None:
        """Player substituted off: 6 s inside, then on the bench for good."""
        kept = _kept(_track(1, [10.0] * 60 + [-6.0] * 60))
        assert kept == list(range(len(kept))) and 55 <= len(kept) <= 75

    def test_a_substitute_enters_play_when_stepping_onto_the_court(self) -> None:
        kept = _kept(_track(1, [-6.0] * 60 + [10.0] * 60))
        assert kept == list(range(120 - len(kept), 120)) and 55 <= len(kept) <= 75

    def test_the_window_is_measured_in_frames_not_in_records(self) -> None:
        """Detection gaps: 10 records inside, a 100-frame hole, then 10 outside. By record count the
        outside run looks 'mostly inside' (a 30-record window spans both); by time it is not."""
        assert _kept(_track(1, [10.0] * 10) + _track(1, [-8.0] * 10, first=110)) == list(range(10))

    def test_each_one_is_judged_on_their_own_and_the_rest_keep_their_order(self) -> None:
        """The ball is never filtered: it is wherever it is thrown."""
        seen = [row for f in range(50) for row in (rec(3, f, (10.0, 7.0)), rec(2, f, (-8.0, 7.0)), ball(f, (0, 0), (-9.0, 7.0)),
                                                   rec(1, f, (12.0, 7.0)))]
        found = filter_in_play(draft(seen), fps=FPS, config=CFG)
        assert_frame_equal(found, draft(row for row in seen if row["track_id"] != 2))

    def test_nobody_stays_nobody(self) -> None:
        assert filter_in_play(draft([]), fps=FPS, config=CFG).is_empty()


class TestUnknownPositions:
    """#20: the camera of the match is not known in every frame. Those frames say nothing about who plays."""

    @staticmethod
    def _unknown(frames: range) -> list[Row]:
        return [rec(1, f, None) for f in frames]

    @pytest.mark.parametrize(("x", "kept"), [(10.0, True), (-8.0, False)])
    def test_they_follow_what_is_known_before_and_after(self, x: float, kept: bool) -> None:
        records = [*self._unknown(range(20)), *_track(1, [x] * 40, first=20), *self._unknown(range(60, 80))]
        assert _kept(records) == (list(range(80)) if kept else [])

    def test_someone_never_placed_is_kept(self) -> None:
        assert _kept(self._unknown(range(30))) == list(range(30))

    def test_they_do_not_count_as_out_of_the_court(self) -> None:
        """Ten frames without a camera in every fifteen: the share of the window is of those that are known."""
        records = [row for start in range(0, 90, 15)
                   for row in (*_track(1, [10.0] * 5, first=start), *self._unknown(range(start + 5, start + 15)))]
        assert _kept(records) == list(range(90))


def test_hysteresis_thresholds_must_be_ordered() -> None:
    """An exit share above the enter share made a constant 0.5 flip every record (review of #84)."""
    with pytest.raises(ValueError, match="exit_fraction"):
        PlayFilterConfig(enter_fraction=0.4, exit_fraction=0.6)


def test_play_filter_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    import playreveal.config as config

    monkeypatch.setattr(config, "_default_config", None)
    monkeypatch.setenv("PLAYREVEAL_DROP_OUT_OF_PLAY", "false")
    monkeypatch.setenv("PLAYREVEAL_PLAY_MARGIN_M", "3.5")
    try:
        cfg = config.get_config()
        assert cfg.drop_out_of_play is False and cfg.play_filter.margin_m == 3.5
    finally:
        config._default_config = None
