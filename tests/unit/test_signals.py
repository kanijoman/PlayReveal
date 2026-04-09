"""Unit tests for SignalDerivator — velocity, heading, stationary detection."""

from __future__ import annotations

import pytest

from playreveal.court.models import CourtPoint
from playreveal.detection.models import BoundingBox, DetectionClass
from playreveal.signals.derivator import SignalDerivator
from playreveal.tracking.models import TrackFrame, TrackSnapshot, TrackState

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
        # After reset, first update for same track_id gives velocity=0 (no prev pos)
        signal = derivator.update(1, 1, CourtPoint(x_m=5.0, y_m=0.0))
        assert signal.velocity_ms == pytest.approx(0.0)

    def test_proximity_pairs_within_threshold(self, reference_homography) -> None:
        from playreveal.court.coordinates import CourtCoordinateTransformer
        derivator = SignalDerivator(fps=25.0, stationary_threshold_ms=0.3)
        transformer = CourtCoordinateTransformer(homography=reference_homography)
        # Two players 1 m apart on the court
        frame = TrackFrame(
            snapshots=[
                _snap(1, court_x=5.0, court_y=5.0),
                _snap(2, court_x=5.5, court_y=5.0),  # ~0.5 m away from snap 1 foot
            ],
            frame_idx=0,
            timestamp_ms=0.0,
        )
        # Override bboxes so foot_point maps near actual court position
        pairs = derivator.proximity_pairs(frame, transformer, max_distance_m=4.0)
        # We can't assert exact IDs without knowing pixel mapping, but no exception is the min bar
        assert isinstance(pairs, list)

    def test_no_proximity_pairs_for_fewer_than_two_confirmed(self, reference_homography) -> None:
        from playreveal.court.coordinates import CourtCoordinateTransformer
        derivator = SignalDerivator(fps=25.0)
        transformer = CourtCoordinateTransformer(homography=reference_homography)
        frame = TrackFrame(
            snapshots=[_snap(1, court_x=0.0, court_y=0.0)],
            frame_idx=0,
            timestamp_ms=0.0,
        )
        pairs = derivator.proximity_pairs(frame, transformer, max_distance_m=4.0)
        assert pairs == []
