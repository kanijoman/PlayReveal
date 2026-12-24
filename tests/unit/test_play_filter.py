"""Unit tests for the in-play person filter (playreveal/tracking/play_filter.py, #70)."""

from __future__ import annotations

import pytest

from playreveal.config import PlayFilterConfig
from playreveal.court.models import CourtPoint
from playreveal.detection.models import BoundingBox, DetectionClass
from playreveal.export.models import EnrichedTrackRecord
from playreveal.tracking.models import TrackState
from playreveal.tracking.play_filter import filter_in_play

pytestmark = pytest.mark.unit

FPS = 10.0
CFG = PlayFilterConfig(margin_m=2.0, window_s=3.0, enter_fraction=0.6, exit_fraction=0.3)


def _rec(track_id: int, frame: int, x: float, y: float = 7.0,
         cls: DetectionClass = DetectionClass.PLAYER) -> EnrichedTrackRecord:
    return EnrichedTrackRecord(
        track_id=track_id, frame_idx=frame, timestamp_ms=frame * 100.0,
        bbox=BoundingBox(x_min=0, y_min=0, x_max=10, y_max=20), court_pos=CourtPoint(x_m=x, y_m=y),
        confidence=0.9, track_state=TrackState.CONFIRMED, detection_class=cls, velocity_ms=0.0,
        acceleration_ms2=0.0, heading_deg=0.0, is_stationary=False,
    )


def _track(track_id: int, xs: list[float], y: float = 7.0, first: int = 0) -> list[EnrichedTrackRecord]:
    return [_rec(track_id, first + i, x, y) for i, x in enumerate(xs)]


def _kept(records: list[EnrichedTrackRecord], track_id: int) -> list[int]:
    return [r.frame_idx for r in filter_in_play(records, fps=FPS, config=CFG) if r.track_id == track_id]


def test_player_inside_the_court_is_kept() -> None:
    assert _kept(_track(1, [10.0] * 100), 1) == list(range(100))


@pytest.mark.parametrize(("x", "y", "kept"), [
    (-1.0, 7.0, True),    # one metre behind the baseline: within the margin
    (-5.0, 7.0, False),   # bench / crowd
    (10.0, 19.0, False),  # public beside the sideline
    (29.5, 7.0, True),    # the margin also applies at the far baseline
])
def test_only_people_within_the_margin_of_the_court_stay(x: float, y: float, kept: bool) -> None:
    assert bool(_kept(_track(1, [x] * 100, y=y), 1)) is kept


def test_a_short_run_outside_does_not_expel_a_player_in_play() -> None:
    """Throw-in or a chase after the ball: 1 s outside in the middle of 10 s of play."""
    xs = [10.0] * 40 + [-6.0] * 10 + [10.0] * 50
    assert _kept(_track(1, xs), 1) == list(range(100))


def test_a_sustained_exit_expels_those_frames_only() -> None:
    """Player substituted off: 6 s inside, then on the bench for good."""
    xs = [10.0] * 60 + [-6.0] * 60
    kept = _kept(_track(1, xs), 1)
    assert kept[0] == 0 and 55 <= kept[-1] <= 75
    assert 119 not in kept


def test_a_substitute_enters_play_when_stepping_onto_the_court() -> None:
    xs = [-6.0] * 60 + [10.0] * 60
    kept = _kept(_track(1, xs), 1)
    assert 0 not in kept and kept[-1] == 119 and 45 <= kept[0] <= 65


class TestUnknownPositions:
    """#20: the camera of the match is not known in every frame. Those frames say nothing about who plays."""

    @staticmethod
    def _unknown(track_id: int, frames: range) -> list[EnrichedTrackRecord]:
        return [_rec(track_id, f, 0.0).model_copy(update={"court_pos": None}) for f in frames]

    @pytest.mark.parametrize(("x", "kept"), [(10.0, True), (-8.0, False)])
    def test_they_follow_what_is_known_before_and_after(self, x: float, kept: bool) -> None:
        records = [*self._unknown(1, range(20)), *_track(1, [x] * 40, first=20), *self._unknown(1, range(60, 80))]
        assert _kept(records, 1) == (list(range(80)) if kept else [])

    def test_someone_never_placed_is_kept(self) -> None:
        assert _kept(self._unknown(1, range(30)), 1) == list(range(30))

    def test_they_do_not_count_as_out_of_the_court(self) -> None:
        """Ten frames without a camera in every fifteen: the share of the window is of those that are known."""
        records = [r for start in range(0, 90, 15)
                   for r in (*_track(1, [10.0] * 5, first=start), *self._unknown(1, range(start + 5, start + 15)))]
        assert _kept(records, 1) == list(range(90))


def test_the_ball_is_never_filtered_and_input_is_not_mutated() -> None:
    ball = [_rec(-1, i, -9.0, cls=DetectionClass.BALL) for i in range(20)]
    records = ball + _track(2, [-6.0] * 20)
    before = list(records)
    out = filter_in_play(records, fps=FPS, config=CFG)
    assert [r.track_id for r in out] == [-1] * 20
    assert records == before


def test_empty_input_gives_empty_output() -> None:
    assert filter_in_play([], fps=FPS, config=CFG) == []


def test_each_track_is_decided_on_its_own() -> None:
    out = filter_in_play(_track(1, [10.0] * 50) + _track(2, [-8.0] * 50), fps=FPS, config=CFG)
    assert {r.track_id for r in out} == {1}


def test_output_keeps_the_input_order() -> None:
    records = [_rec(t, f, 10.0) for f in range(5) for t in (3, 1)]
    out = filter_in_play(records, fps=FPS, config=CFG)
    assert out == records


def test_pipeline_cleaning_drops_people_out_of_play_only_when_calibrated() -> None:
    from playreveal.config import Phase1Config
    from playreveal.tracking.cleaning import clean_records

    cfg = Phase1Config(min_track_frames=1)
    records = _track(1, [10.0] * 30) + _track(2, [-8.0] * 30)
    calibrated = clean_records(records, fps=FPS, cfg=cfg, stretches=[range(30)])
    assert {r.track_id for r in calibrated} == {1}
    nowhere = [r.model_copy(update={"court_pos": None}) for r in records]
    assert {r.track_id for r in clean_records(nowhere, fps=FPS, cfg=cfg, stretches=[])} == {1, 2}
    off = clean_records(records, fps=FPS, cfg=cfg.model_copy(update={"drop_out_of_play": False}),
                        stretches=[range(30)])
    assert {r.track_id for r in off} == {1, 2}


def test_hysteresis_thresholds_must_be_ordered() -> None:
    """An exit share above the enter share made a constant 0.5 flip every record (review of #84)."""
    with pytest.raises(ValueError, match="exit_fraction"):
        PlayFilterConfig(enter_fraction=0.4, exit_fraction=0.6)


def test_the_window_is_measured_in_frames_not_in_records() -> None:
    """Detection gaps: 10 records inside, a 100-frame hole, then 10 outside. By record count the
    outside run looks 'mostly inside' (a 30-record window spans both); by time it is not."""
    records = _track(1, [10.0] * 10) + _track(1, [-8.0] * 10, first=110)
    kept = _kept(records, 1)
    assert kept and max(kept) < 110


def test_proximity_pairs_of_dropped_people_are_dropped_too() -> None:
    from playreveal.export.models import ProximityRecord
    from playreveal.tracking.cleaning import clean_proximity

    kept = filter_in_play(_track(1, [10.0] * 5) + _track(2, [-8.0] * 5) + _track(4, [11.0] * 5), fps=FPS, config=CFG)

    def pair(a: int, b: int) -> ProximityRecord:
        return ProximityRecord(track_id_a=a, track_id_b=b, frame_idx=2, timestamp_ms=200.0, distance_m=1.0)

    assert clean_proximity([pair(1, 2), pair(1, 4)], kept) == [pair(1, 4)]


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
