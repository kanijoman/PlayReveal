"""Unit tests for SignalDerivator — velocity, heading, stationary detection."""

from __future__ import annotations

import pytest

from playreveal.court.models import CourtPoint
from playreveal.detection.models import BoundingBox, DetectionClass
from playreveal.signals.derivator import SignalDerivator
from playreveal.tracking.models import TrackSnapshot, TrackState

pytestmark = pytest.mark.unit


def _snap(
    track_id: int,
    court_x: float,
    court_y: float,
    frame_idx: int = 0,
    ts_ms: float = 0.0,
    state: TrackState = TrackState.CONFIRMED,
) -> TrackSnapshot:
    # We store court coords in the snapshot via bbox position for convenience;
    # the actual court coords are passed to SignalDerivator.update() separately.
    return TrackSnapshot(
        track_id=track_id,
        bbox=BoundingBox(
            x_min=court_x * 40.0,
            y_min=court_y * 40.0,
            x_max=court_x * 40.0 + 60.0,
            y_max=court_y * 40.0 + 120.0,
        ),
        detection_class=DetectionClass.PLAYER,
        state=state,
        frame_idx=frame_idx,
        timestamp_ms=ts_ms,
        confidence=0.85,
    )


class TestSignalDerivator:
    def test_velocity_zero_for_stationary_player(self) -> None:
        """Player that never moves should have ~0 velocity."""
        # fps=1 so dt=1 second; position unchanged
        derivator = SignalDerivator(fps=1.0, stationary_threshold_ms=0.3)
        derivator.update(1, 0, CourtPoint(x_m=5.0, y_m=5.0))
        signal = derivator.update(1, 1, CourtPoint(x_m=5.0, y_m=5.0))
        assert signal.velocity_ms == pytest.approx(0.0, abs=1e-6)

    def test_velocity_non_zero_for_moving_player(self) -> None:
        """Player moving 5 m in 1 s (fps=1) should have velocity ≈ 5 m/s."""
        derivator = SignalDerivator(fps=1.0, stationary_threshold_ms=0.3)
        derivator.update(1, 0, CourtPoint(x_m=0.0, y_m=0.0))
        signal = derivator.update(1, 1, CourtPoint(x_m=5.0, y_m=0.0))
        assert signal.velocity_ms == pytest.approx(5.0, abs=0.1)

    def test_is_stationary_for_slow_player(self) -> None:
        derivator = SignalDerivator(fps=1.0, stationary_threshold_ms=0.3)
        derivator.update(1, 0, CourtPoint(x_m=0.0, y_m=0.0))
        # Move only 0.01 m in 1 s → velocity 0.01 m/s < 0.3 threshold
        signal = derivator.update(1, 1, CourtPoint(x_m=0.01, y_m=0.0))
        assert signal.is_stationary is True

    def test_heading_east_when_moving_positive_x(self) -> None:
        """Moving in +x maps to heading ~ 0° (atan2(0, positive) = 0)."""
        derivator = SignalDerivator(fps=1.0, stationary_threshold_ms=0.3)
        derivator.update(1, 0, CourtPoint(x_m=0.0, y_m=7.5))
        signal = derivator.update(1, 1, CourtPoint(x_m=5.0, y_m=7.5))
        # atan2(dy=0, dx=5) = 0 degrees
        assert signal.heading_deg == pytest.approx(0.0, abs=1.0)

    def test_reset_clears_state(self) -> None:
        derivator = SignalDerivator(fps=1.0, stationary_threshold_ms=0.3)
        derivator.update(1, 0, CourtPoint(x_m=0.0, y_m=0.0))
        derivator.reset()
        # After reset the first update of the track has no previous position: speed unknown
        signal = derivator.update(1, 1, CourtPoint(x_m=5.0, y_m=0.0))
        assert signal.velocity_ms is None


class TestSignalDerivatorOcclusionGap:
    """Regression: velocity spikes when a track reappears after a long occlusion gap.

    Bug: SignalDerivator always used dt=1/fps regardless of how many frames had
    elapsed since the last detection.  A ball that moved 2 m over 30 frames at
    30 fps was reported at 60 m/s (2 ÷ 1/30) instead of the correct 2 m/s
    (2 ÷ 1.0 s).  Caused avg_ball_speed to read 64+ m/s in the UI.

    Fix: track prev_frame_idx per track_id and compute real_dt = gap / fps.
    When gap > max_gap_frames the velocity is reset to 0 (occlusion restart)
    to avoid phantom velocities from unrelated re-appearances.
    """

    def test_long_gap_leaves_the_velocity_unknown(self) -> None:
        """Ball unseen for 30 frames (> default max_gap_frames=10) → velocity unknown (None)."""
        derivator = SignalDerivator(fps=30.0, stationary_threshold_ms=0.3)
        derivator.update(1, frame_idx=0, position=CourtPoint(x_m=0.0, y_m=0.0))
        signal = derivator.update(1, frame_idx=30, position=CourtPoint(x_m=2.0, y_m=0.0))
        # Old (buggy) result: 2 / (1/30) = 60 m/s
        assert signal.velocity_ms is None

    def test_short_gap_uses_real_elapsed_time(self) -> None:
        """Ball moves 3 m over 3 frames at fps=30 → real_dt=0.1 s → 30 m/s."""
        derivator = SignalDerivator(fps=30.0, stationary_threshold_ms=0.3)
        derivator.update(1, frame_idx=0, position=CourtPoint(x_m=0.0, y_m=0.0))
        signal = derivator.update(1, frame_idx=3, position=CourtPoint(x_m=3.0, y_m=0.0))
        # real_dt = 3/30 = 0.1 s; velocity = 3 / 0.1 = 30 m/s
        assert signal.velocity_ms == pytest.approx(30.0, abs=0.1)

    def test_consecutive_frames_unaffected(self) -> None:
        """Gap=1 (consecutive) still uses 1-frame real_dt correctly."""
        derivator = SignalDerivator(fps=10.0, stationary_threshold_ms=0.3)
        derivator.update(1, frame_idx=0, position=CourtPoint(x_m=0.0, y_m=0.0))
        signal = derivator.update(1, frame_idx=1, position=CourtPoint(x_m=5.0, y_m=0.0))
        # real_dt = 1/10 = 0.1 s; velocity = 5 / 0.1 = 50 m/s
        assert signal.velocity_ms == pytest.approx(50.0, abs=0.1)

    def test_acceleration_zero_on_occlusion_restart(self) -> None:
        """No acceleration spike when a track reappears after a large gap."""
        derivator = SignalDerivator(fps=30.0, stationary_threshold_ms=0.3)
        derivator.update(1, frame_idx=0, position=CourtPoint(x_m=0.0, y_m=0.0))
        # Simulate the track moving fast before occlusion
        derivator.update(1, frame_idx=1, position=CourtPoint(x_m=1.0, y_m=0.0))
        # Long gap → should reset
        signal = derivator.update(1, frame_idx=50, position=CourtPoint(x_m=5.0, y_m=0.0))
        assert signal.velocity_ms is None
        assert signal.acceleration_ms2 == pytest.approx(0.0, abs=1e-6)


class TestUnknownSpeedIsNotZero:
    """#144 regression: the first record of a track (or after an occlusion restart) was written
    as velocity 0, heading 0 and stationary, biasing the mean speed and counting as standing
    still an instant that was never measured. Unknown is now None."""

    @pytest.mark.parametrize("second_frame", [None, 50])  # first record / restart beyond max_gap_frames
    def test_unmeasured_record_has_no_speed_heading_or_stationary_flag(self, second_frame: int | None) -> None:
        derivator = SignalDerivator(fps=30.0, stationary_threshold_ms=0.3)
        if second_frame is not None:
            derivator.update(1, 0, CourtPoint(x_m=0.0, y_m=0.0))
        signal = derivator.update(1, second_frame or 0, CourtPoint(x_m=1.0, y_m=0.0))
        assert (signal.velocity_ms, signal.heading_deg, signal.is_stationary) == (None, None, None)

    def test_a_position_nobody_knows_neither_moves_nor_restarts_the_track(self) -> None:
        """The camera of a match may not see where someone stands (#20): the next speed is since the last place known."""
        derivator = SignalDerivator(fps=1.0, stationary_threshold_ms=0.3)
        derivator.update(1, 0, CourtPoint(x_m=0.0, y_m=0.0))
        unseen = derivator.update(1, 1, None)
        assert (unseen.velocity_ms, unseen.acceleration_ms2, unseen.heading_deg, unseen.is_stationary) == (
            None, 0.0, None, None)
        assert derivator.update(1, 2, CourtPoint(x_m=4.0, y_m=0.0)).velocity_ms == pytest.approx(2.0)

    def test_a_measured_record_still_has_all_three(self) -> None:
        derivator = SignalDerivator(fps=1.0, stationary_threshold_ms=0.3)
        derivator.update(1, 0, CourtPoint(x_m=0.0, y_m=0.0))
        signal = derivator.update(1, 1, CourtPoint(x_m=0.0, y_m=0.0))
        assert (signal.velocity_ms, signal.is_stationary) == (0.0, True)  # standing still is a measurement
        assert signal.heading_deg is not None
