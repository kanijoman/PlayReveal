"""How someone moves, from where they stand in each frame (playreveal/signals/motion.py, #194)."""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np
import pytest

from playreveal.config import MotionConfig
from playreveal.signals.motion import UNKNOWN, Motion, motion_of

pytestmark = pytest.mark.unit

FPS = 25.0
CFG = MotionConfig(window_s=1.0, max_gap_s=0.4, max_jump_m=3.0, max_speed_ms=10.0, stationary_ms=0.3)


def _motion(frames: Iterable[int], place: Callable[[float], tuple[float, float]], fps: float = FPS) -> list[Motion]:
    """Of someone who is at `place(t)` at the second t of each frame."""
    numbers = np.array(list(frames))
    return motion_of(numbers, np.array([place(f / fps) for f in numbers], float).reshape(-1, 2), fps, CFG)


def _speeds(motions: list[Motion]) -> np.ndarray:
    return np.array([np.nan if m.velocity_ms is None else m.velocity_ms for m in motions])


class TestSpeed:
    @pytest.mark.parametrize("fps", [5.0, 12.5, 25.0, 50.0])
    def test_a_steady_run_has_one_speed_and_one_direction_from_end_to_end(self, fps: float) -> None:
        motions = _motion(range(int(3 * fps)), lambda t: (2 + 3 * t, 1 + 4 * t), fps)
        assert _speeds(motions) == pytest.approx(5.0)
        assert [m.heading_deg for m in motions] == pytest.approx([53.13] * len(motions), abs=0.01)
        assert [m.acceleration_ms2 for m in motions] == pytest.approx([0.0] * len(motions), abs=1e-6)
        assert not any(m.is_stationary for m in motions)

    def test_a_box_that_jumps_is_not_a_sprint_regression(self) -> None:
        """Symptom: the feet that someone else covers for a moment take the box a metre away and back. The speed was that
        of the jump, over 20 m/s, and the distance came out 50-70 % too long."""
        walk = _motion(range(250), lambda t: (5 + 1.5 * t, 6 + (0.8 if int(t * FPS) % 20 in (7, 8) else 0.0)))
        speeds = _speeds(walk)
        assert speeds.max() < 2.5 and speeds.sum() / FPS == pytest.approx(1.5 * 10, rel=0.1)

    def test_a_sprint_keeps_its_length_and_nearly_all_its_top_speed(self) -> None:
        """Smoothing must not eat what it measures: from still to 7 m/s in 1.75 s, 2 s at it and still again in 1.4 s."""
        speed = np.interp(np.arange(0, 8, 1 / FPS), [1, 2.75, 4.75, 6.15], [0, 7, 7, 0])
        along = np.cumsum(speed) / FPS
        got = _speeds(_motion(range(len(along)), lambda t: (float(along[round(t * FPS)]), 7.0)))
        assert got.sum() == pytest.approx(speed.sum(), rel=0.01) and got.max() == pytest.approx(7.0, abs=0.05)
        assert np.abs(got - speed).max() < 0.6  # at the instants at which they change pace

    def test_who_stands_still_while_the_box_trembles_is_still(self) -> None:
        tremble = np.random.default_rng(0).normal(0, 0.05, (200, 2))  # as measured in three matches
        motions = _motion(range(200), lambda t: tuple(tremble[round(t * FPS)]))
        assert np.mean([bool(m.is_stationary) for m in motions]) > 0.95

    def test_the_acceleration_is_that_of_the_speed(self) -> None:
        motions = _motion(range(75), lambda t: (t**2, 7.0))  # 2 m/s2
        assert [m.acceleration_ms2 for m in motions[25:-25]] == pytest.approx([2.0] * 25, abs=0.05)
        slowing = _motion(range(75), lambda t: (6 * t - t**2, 7.0))
        assert all(m.acceleration_ms2 < -1.5 for m in slowing[25:-25])


class TestHoles:
    """What nobody saw is not measured: unknown is None, never 0 (#144)."""

    @pytest.mark.parametrize("fps", [12.5, 25.0, 50.0])
    def test_one_up_to_the_limit_is_bridged_and_a_longer_one_begins_again(self, fps: float) -> None:
        """In seconds: ten frames are 0.4 s at 25 fps and 0.2 at 50 (#113). Behind the hole he is 2 m further on."""
        limit = int(0.4 * fps)
        for gap, bridged in ((limit, True), (limit + 1, False)):
            before = range(int(2 * fps))
            after = range(before.stop - 1 + gap, before.stop - 1 + gap + len(before))
            speeds = _speeds(_motion([*before, *after], lambda t, end=before.stop / fps: (2.0 if t >= end else 0.0, 5.0), fps))
            assert (np.nanmax(speeds) > 1.0) == bridged

    def test_the_speed_is_over_the_time_that_really_went_by_regression(self) -> None:
        """Symptom (#105): 2 m/s after five frames without seeing him were 10, and so with the acceleration."""
        seen = [f for f in range(100) if f % 7 < 3]
        assert _speeds(_motion(seen, lambda t: (2 * t, 5.0))) == pytest.approx(2.0)
        faster = [m.acceleration_ms2 for m, f in zip(_motion(seen, lambda t: (t**2, 5.0)), seen, strict=True) if 25 <= f <= 75]
        assert faster == pytest.approx([2.0] * len(faster), abs=0.05)

    def test_a_glimpse_is_too_little_to_measure(self) -> None:
        assert _motion(range(8), lambda t: (5 * t, 5.0)) == [UNKNOWN] * 8
        assert _motion([3], lambda t: (0.0, 0.0)) == [UNKNOWN] and _motion([], lambda t: (0.0, 0.0)) == []
        assert (UNKNOWN.velocity_ms, UNKNOWN.heading_deg, UNKNOWN.is_stationary, UNKNOWN.acceleration_ms2) == (None, None, None, 0.0)


class TestAnotherPerson:
    def test_a_number_that_goes_to_someone_else_is_not_a_sprint(self) -> None:
        """The tracker takes one player for another 6 m away: each one walks at 1.5 m/s before and after."""
        speeds = _speeds(_motion(range(100), lambda t: (1.5 * t + (6.0 if t >= 2 else 0.0), 5.0)))
        assert speeds == pytest.approx(1.5)

    def test_nobody_runs_faster_than_a_person_can(self) -> None:
        """Jumps each too small to be someone else: together, a speed that is not true and hence not known."""
        motions = _motion(range(100), lambda t: (2.4 * min(max(0, int(t * FPS) - 48), 5), 5.0))
        speeds = _speeds(motions)
        assert np.isnan(speeds).any() and np.nanmax(speeds) <= 10.0
        assert all(m == UNKNOWN for m in motions if m.velocity_ms is None)
