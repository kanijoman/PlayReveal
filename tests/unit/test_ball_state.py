"""Unit tests for ball in hand vs in flight (playreveal/tracking/ball_state.py, #36)."""

from __future__ import annotations

import pytest

from playreveal.config import BallContactConfig
from playreveal.court.models import CourtPoint
from playreveal.detection.models import BoundingBox, DetectionClass
from playreveal.export.models import EnrichedTrackRecord
from playreveal.tracking.ball_interpolation import interpolate_ball_positions
from playreveal.tracking.ball_state import resolve_ball_contact
from playreveal.tracking.models import TrackState

pytestmark = pytest.mark.unit

FPS = 10.0
CFG = BallContactConfig(min_contact_s=0.5, gap_s=0.2, margin_frac=0.1)  # 5 frames, gap of 2 frames


def _rec(track_id: int, frame: int, box: tuple[float, float, float, float], court: tuple[float, float],
         cls: DetectionClass = DetectionClass.PLAYER, velocity: float | None = 0.0) -> EnrichedTrackRecord:
    return EnrichedTrackRecord(
        track_id=track_id, frame_idx=frame, timestamp_ms=frame * 100.0,
        bbox=BoundingBox(x_min=box[0], y_min=box[1], x_max=box[2], y_max=box[3]),
        court_pos=CourtPoint(x_m=court[0], y_m=court[1]), confidence=0.9,
        track_state=TrackState.CONFIRMED, detection_class=cls, velocity_ms=velocity,
        acceleration_ms2=0.0, heading_deg=0.0, is_stationary=False,
    )


_PLAYER_BOX = (100.0, 100.0, 160.0, 280.0)  # 60 x 180 px


def _player(frames: range, court: tuple[float, float] = (10.0, 5.0)) -> list[EnrichedTrackRecord]:
    return [_rec(1, f, _PLAYER_BOX, court) for f in frames]


def _ball(frame: int, cx: float, cy: float, court: tuple[float, float], velocity: float = 0.0) -> EnrichedTrackRecord:
    return _rec(-1, frame, (cx - 10, cy - 10, cx + 10, cy + 10), court, DetectionClass.BALL, velocity)


def _resolved(records: list[EnrichedTrackRecord]) -> list[EnrichedTrackRecord]:
    return [r for r in resolve_ball_contact(records, fps=FPS, config=CFG) if r.track_id == -1]


def test_ball_in_the_hands_takes_the_position_of_the_player_holding_it() -> None:
    """A ball at the hip is at the player's floor position, not where its pixel hits the floor."""
    balls = [_ball(f, 130, 200, court=(3.0, 3.0)) for f in range(10)]
    out = _resolved(_player(range(10)) + balls)
    assert all(not r.ball_in_flight for r in out)
    assert all((r.court_pos.x_m, r.court_pos.y_m) == (10.0, 5.0) for r in out)


def test_ball_away_from_every_player_is_in_flight() -> None:
    balls = [_ball(f, 600 + 20 * f, 50, court=(20.0 + f, 2.0)) for f in range(10)]
    out = _resolved(_player(range(10)) + balls)
    assert all(r.ball_in_flight for r in out)


def test_in_flight_nothing_of_the_floor_projection_is_left_regression() -> None:
    """#20. Symptom: a ball in the air kept its projection on the floor as its position, and a speed of 0,
    a measurement (#144), pulled the mean speed of the ball down in the report."""
    balls = [_ball(f, 600 + 20 * f, 50, court=(20.0 + 5 * f, 2.0), velocity=50.0) for f in range(10)]
    out = _resolved(_player(range(10)) + balls)
    assert all((r.court_pos, r.velocity_ms, r.heading_deg, r.is_stationary) == (None,) * 4 for r in out)
    assert all(r.acceleration_ms2 == 0.0 and r.is_in_court for r in out)


def test_in_the_hands_of_someone_nobody_can_place_it_has_no_place_either() -> None:
    nowhere = [r.model_copy(update={"court_pos": None, "velocity_ms": None}) for r in _player(range(5))]
    balls = [_ball(f, 130, 200, court=(3.0, 3.0)) for f in range(10)]
    out = _resolved(nowhere + _player(range(5, 10)) + balls)
    assert not any(r.ball_in_flight for r in out)
    assert [r.court_pos is None for r in out] == [True] * 5 + [False] * 5
    assert [r.velocity_ms for r in out] == [None] * 5 + [0.0] * 5


def test_ball_crossing_a_player_box_in_flight_is_not_held() -> None:
    """A pass in front of a defender overlaps his box for a few frames only."""
    balls = ([_ball(f, 300 - 40 * f, 150, court=(1.0, 1.0)) for f in range(2)]
             + [_ball(f, 130, 150, court=(1.0, 1.0)) for f in range(2, 4)]
             + [_ball(f, 130 - 40 * (f - 3), 150, court=(1.0, 1.0)) for f in range(4, 8)])
    out = _resolved(_player(range(8)) + balls)
    assert all(r.ball_in_flight for r in out)


def test_short_detection_gaps_do_not_break_a_hold() -> None:
    balls = [_ball(f, 130, 200, court=(3.0, 3.0)) for f in (0, 1, 3, 4, 6, 7)]  # ball hidden by the hands
    out = _resolved(_player(range(8)) + balls)
    assert all(not r.ball_in_flight for r in out)


def test_the_ball_goes_to_the_nearest_of_two_overlapping_players() -> None:
    other = [_rec(2, f, (110.0, 100.0, 170.0, 280.0), (11.0, 5.0)) for f in range(10)]
    balls = [_ball(f, 164, 200, court=(0.0, 0.0)) for f in range(10)]  # closer to player 2's centre
    out = _resolved(_player(range(10)) + other + balls)
    assert all(r.court_pos.x_m == 11.0 for r in out)


def test_players_and_empty_input_are_untouched() -> None:
    players = _player(range(5))
    assert resolve_ball_contact(players, fps=FPS, config=CFG) == players
    assert resolve_ball_contact([], fps=FPS, config=CFG) == []


def test_interpolation_never_bridges_a_flight() -> None:
    """The linear fill assumed the ground plane: with the ball in the air it invented positions."""
    held = [_ball(f, 130, 200, court=(3.0, 3.0)) for f in range(6)]
    flight = [_ball(f, 900, 50, court=(25.0, 2.0)) for f in (30, 31)]
    resolved = resolve_ball_contact(_player(range(32)) + held + flight, fps=FPS, config=CFG)
    out = interpolate_ball_positions(resolved, fps=FPS)
    assert not [r for r in out if r.detection_class == DetectionClass.BALL and 6 <= r.frame_idx < 30]


def test_flight_flag_defaults_to_false_and_is_exported() -> None:
    rec = _ball(0, 130, 200, (3.0, 3.0))
    assert rec.ball_in_flight is False


def test_pipeline_cleaning_resolves_the_ball_only_when_calibrated() -> None:
    from playreveal.config import Phase1Config
    from playreveal.tracking.cleaning import clean_records

    cfg = Phase1Config(min_track_frames=1)
    records = _player(range(10)) + [_ball(f, 600, 50, court=(20.0, 2.0)) for f in range(10)]
    calibrated = clean_records(records, fps=FPS, cfg=cfg, stretches=[range(10)])
    assert all(r.ball_in_flight for r in calibrated if r.track_id == -1)
    plain = clean_records(records, fps=FPS, cfg=cfg, stretches=[])
    assert not any(r.ball_in_flight for r in plain)  # court positions mean nothing without a calibration


class TestTheBallAcrossACut:
    """#20: a shot ends and another one of the same court begins. The ball does not go from one to the other."""

    @staticmethod
    def _cleaned(records: list[EnrichedTrackRecord], stretches: list[range]) -> list[EnrichedTrackRecord]:
        from playreveal.config import Phase1Config
        from playreveal.tracking.cleaning import clean_records

        cfg = Phase1Config(min_track_frames=1, ball_contact=CFG)
        return [r for r in clean_records(records, fps=FPS, cfg=cfg, stretches=stretches) if r.track_id == -1]

    def test_a_contact_does_not_last_from_one_shot_to_the_next(self) -> None:
        """Three frames in his hands on each side of the cut: five in a row are a contact, three are not."""
        records = _player(range(6)) + [_ball(f, 130, 200, court=(3.0, 3.0)) for f in range(6)]
        assert not any(r.ball_in_flight for r in self._cleaned(records, [range(6)]))
        assert all(r.ball_in_flight for r in self._cleaned(records, [range(3), range(3, 6)]))

    def test_no_position_is_made_up_between_two_shots(self) -> None:
        seen = [*range(6), *range(12, 18)]
        records = _player(range(18)) + [_ball(f, 130, 200, court=(3.0, 3.0)) for f in seen]
        assert [r.frame_idx for r in self._cleaned(records, [range(18)]) if r.interpolated] == list(range(6, 12))
        assert not any(r.interpolated for r in self._cleaned(records, [range(9), range(9, 18)]))

    def test_the_frames_without_a_court_are_left_as_they_are(self) -> None:
        records = _player(range(10)) + [_ball(f, 600, 50, court=(20.0, 2.0)) for f in range(10)]
        out = self._cleaned(records, [range(5)])
        assert [r.ball_in_flight for r in out] == [True] * 5 + [False] * 5 and out[5:] == records[-5:]

    def test_the_records_keep_their_order(self) -> None:
        records = [r for f in range(12) for r in (*_player(range(f, f + 1)), _ball(f, 130, 200, court=(3.0, 3.0)))]
        out = self._cleaned(records, [range(6), range(6, 12)])
        assert [r.frame_idx for r in out] == list(range(12))


class TestTheBallMovesLikeItsHolder:
    """Review of #86 and #194. Symptoms: the first record after a change of holder got the distance between the two as
    speed; stationary, heading and in-court were those of the discarded floor projection; and dribbling, a ball whose
    speed was measured apart from that of its holder jumped with his box."""

    def test_it_takes_all_of_his_movement_with_the_place(self) -> None:
        his = {"velocity_ms": 4.2, "acceleration_ms2": -1.5, "heading_deg": 100.0, "is_stationary": False, "is_in_court": True}
        player = [_rec(1, f, _PLAYER_BOX, (10.0 + 0.5 * f, 5.0)).model_copy(update=his) for f in range(10)]
        projected = {"heading_deg": 7.0, "is_stationary": True, "is_in_court": False}  # on the floor behind him
        balls = [_ball(f, 130, 200, court=(-9.0, 5.0), velocity=99.0).model_copy(update=projected) for f in range(10)]
        out = _resolved(player + balls)
        assert [r.court_pos for r in out] == [r.court_pos for r in player]
        assert all({name: getattr(r, name) for name in his} == his for r in out)

    def test_from_one_player_to_another_there_is_no_sprint(self) -> None:
        a = [_rec(1, f, _PLAYER_BOX, (10.0, 5.0), velocity=1.0) for f in range(10)]
        b = [_rec(2, f, (400.0, 100.0, 460.0, 280.0), (12.0, 5.0), velocity=3.0) for f in range(10)]
        balls = ([_ball(f, 130, 200, court=(0.0, 0.0)) for f in range(5)]
                 + [_ball(f, 430, 200, court=(0.0, 0.0)) for f in range(5, 10)])
        assert [r.velocity_ms for r in _resolved(a + b + balls)] == [1.0] * 5 + [3.0] * 5


class TestContactLimits:
    """Review of #86. Symptom: the limits in frames were rounded the loose way."""

    def test_frame_limits_are_never_looser_than_the_configured_seconds(self) -> None:
        """24 fps: 0.3 s is 7.2 frames (needs 8) and 0.2 s is 4.8 (at most 4 apart)."""
        cfg = BallContactConfig(min_contact_s=0.3, gap_s=0.2, margin_frac=0.1)
        seven = [_ball(f, 130, 200, court=(3.0, 3.0)) for f in range(7)]
        out = [r for r in resolve_ball_contact(_player(range(7)) + seven, fps=24.0, config=cfg)
               if r.track_id == -1]
        assert all(r.ball_in_flight for r in out)
        eight = [_ball(f, 130, 200, court=(3.0, 3.0)) for f in range(8)]
        out = [r for r in resolve_ball_contact(_player(range(8)) + eight, fps=24.0, config=cfg)
               if r.track_id == -1]
        assert not any(r.ball_in_flight for r in out)
        split = [_ball(f, 130, 200, court=(3.0, 3.0)) for f in (0, 1, 2, 3, 4, 10, 11, 12, 13, 14)]
        out = [r for r in resolve_ball_contact(_player(range(15)) + split, fps=24.0, config=cfg)
               if r.track_id == -1]
        assert all(r.ball_in_flight for r in out)  # a 6-frame hole is over 0.2 s: two short contacts

    def test_exact_seconds_are_not_pushed_up_by_float_noise(self) -> None:
        """0.3 s at 10 fps is 3 frames (0.3 * 10 = 3.0000000000000004 must not become 4)."""
        cfg = BallContactConfig(min_contact_s=0.3, gap_s=0.2, margin_frac=0.1)
        balls = [_ball(f, 130, 200, court=(3.0, 3.0)) for f in range(3)]
        out = [r for r in resolve_ball_contact(_player(range(3)) + balls, fps=10.0, config=cfg)
               if r.track_id == -1]
        assert not any(r.ball_in_flight for r in out)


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
