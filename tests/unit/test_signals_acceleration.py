"""Acceleration must use the real elapsed time and ignore the unknown first velocity (#105)."""

from __future__ import annotations

import pytest

from playreveal.court.models import CourtPoint
from playreveal.signals.derivator import SignalDerivator

pytestmark = pytest.mark.unit

FPS = 25.0


def _run(points: list[tuple[int, float]]) -> list[float]:
    """Acceleration of one track at each (frame, x_m) point."""
    derivator = SignalDerivator(fps=FPS)
    return [derivator.update(1, f, CourtPoint(x_m=x, y_m=0.0)).acceleration_ms2 for f, x in points]


class TestAccelerationRegression:
    def test_acceleration_after_a_gap_divides_by_the_real_elapsed_time(self) -> None:
        """Symptom: 1 → 2 m/s over a 5-frame gap at 25 fps gave 25 m/s² (the real value is 5)."""
        # v = 1 m/s between frames 0-1; v = 2 m/s over the 5-frame gap 1-6.
        accel = _run([(0, 0.0), (1, 0.04), (6, 0.04 + 2.0 * 0.2)])
        assert accel[2] == pytest.approx(5.0)

    def test_second_record_of_a_track_has_no_acceleration_regression(self) -> None:
        """Symptom: a player entering at 6 m/s showed 150 m/s² on his second record (0 → 6 in one frame)."""
        accel = _run([(0, 0.0), (1, 0.24), (2, 0.48)])
        assert accel[:2] == [0.0, 0.0]
        assert accel[2] == pytest.approx(0.0, abs=1e-9)

    def test_record_after_a_restart_has_no_acceleration(self) -> None:
        """Beyond max_gap_frames the speed restarts: the next record must not inherit the old one."""
        accel = _run([(0, 0.0), (1, 0.24), (40, 5.0), (41, 5.24)])
        assert accel[2:] == [0.0, 0.0]

    @pytest.mark.parametrize("gap", [1, 2, 5])
    def test_constant_acceleration_is_recovered_whatever_the_gap(self, gap: int) -> None:
        """x = a t² / 2 with a = 2 m/s²: the estimate is the same sampled every `gap` frames."""
        a = 2.0
        points = [(f, a * (f / FPS) ** 2 / 2) for f in range(0, 8 * gap + 1, gap)]
        accel = _run(points)
        # Backward differences of speed over `gap` frames lag half a step: a·(1 − 0) within tolerance.
        assert accel[-1] == pytest.approx(a, rel=0.2)
