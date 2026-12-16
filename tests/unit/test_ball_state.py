"""Unit tests for ball in hand vs in flight (playreveal/tracking/ball_state.py, #36)."""

from __future__ import annotations

import pytest

from playreveal.config import BallContactConfig
from playreveal.court.models import CourtPoint
from playreveal.detection.models import BoundingBox, DetectionClass
from playreveal.export.models import EnrichedTrackRecord
from playreveal.pipeline.phase1 import interpolate_ball_positions
from playreveal.tracking.ball_state import resolve_ball_contact
from playreveal.tracking.models import TrackState

pytestmark = pytest.mark.unit

FPS = 10.0
CFG = BallContactConfig(min_contact_s=0.5, gap_s=0.2, margin_frac=0.1)  # 5 frames, gap of 2 frames


def _rec(track_id: int, frame: int, box: tuple[float, float, float, float], court: tuple[float, float],
         cls: DetectionClass = DetectionClass.PLAYER, velocity: float = 0.0) -> EnrichedTrackRecord:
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


def test_flight_has_no_velocity_instead_of_the_spike_of_the_floor_projection() -> None:
    balls = [_ball(f, 600 + 20 * f, 50, court=(20.0 + 5 * f, 2.0), velocity=50.0) for f in range(10)]
    out = _resolved(_player(range(10)) + balls)
    assert all(r.velocity_ms == 0.0 and r.acceleration_ms2 == 0.0 for r in out)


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


def test_held_ball_moves_with_the_holder_and_gets_a_real_velocity() -> None:
    player = [_rec(1, f, _PLAYER_BOX, (10.0 + 0.5 * f, 5.0)) for f in range(10)]  # 5 m/s at 10 fps
    balls = [_ball(f, 130, 200, court=(0.0, 0.0), velocity=99.0) for f in range(10)]
    out = _resolved(player + balls)
    assert out[5].velocity_ms == pytest.approx(5.0)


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
    from playreveal.pipeline.phase1 import clean_records

    cfg = Phase1Config(min_track_frames=1)
    records = _player(range(10)) + [_ball(f, 600, 50, court=(20.0, 2.0)) for f in range(10)]
    calibrated = clean_records(records, fps=FPS, cfg=cfg, calibrated=True)
    assert all(r.ball_in_flight for r in calibrated if r.track_id == -1)
    plain = clean_records(records, fps=FPS, cfg=cfg, calibrated=False)
    assert not any(r.ball_in_flight for r in plain)  # court positions mean nothing without a calibration
