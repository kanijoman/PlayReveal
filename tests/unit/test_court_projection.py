"""Where on the court is what is seen in a video (playreveal/court/coordinates.py)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from playreveal.court.coordinates import VideoCourt, still_court
from playreveal.court.models import HomographyMatrix

pytestmark = pytest.mark.unit

FPS = 25.0


def _camera() -> tuple[HomographyMatrix, np.ndarray]:
    """A 1080p broadcast-like view: pixel → court homography and its inverse (court → pixel)."""
    pixels = np.float32([[560, 200], [1360, 200], [1820, 1000], [100, 1000]])
    court = np.float32([[0, 15], [28, 15], [28, 0], [0, 0]])
    matrix = cv2.getPerspectiveTransform(pixels, court).astype(np.float64)
    return HomographyMatrix(matrix=matrix), np.linalg.inv(matrix)


def _to_pixels(inverse: np.ndarray, places: np.ndarray) -> np.ndarray:
    seen = np.column_stack([places, np.ones(len(places))]) @ inverse.T
    return seen[:, :2] / seen[:, 2:]


class TestSubPixelProjection:
    """#111. The foot point was cut to an integer pixel before the homography."""

    def test_a_foot_between_pixels_is_not_rounded_regression(self) -> None:
        homography = HomographyMatrix(matrix=np.diag([0.01, 0.01, 1.0]))
        assert homography.apply(np.array([[100.5, 200.5]])) == pytest.approx(np.array([[1.005, 2.005]]), abs=1e-9)

    def test_a_two_metre_walk_far_from_the_camera_measures_two_metres_regression(self) -> None:
        """Symptom: a 2.00 m diagonal walk at 1 m/s measured 2.22 m and its speed jumped 0.39-2.00 m/s."""
        homography, inverse = _camera()
        walk = np.array([10.0, 13.0]) + np.linspace(0, 1.4142, 51)[:, None]
        steps = np.linalg.norm(np.diff(homography.apply(_to_pixels(inverse, walk)), axis=0), axis=1)
        assert steps.sum() == pytest.approx(2.0, rel=0.01)
        assert np.ptp(steps) * FPS < 0.05  # m/s


class TestPlaces:
    """In a video each one is placed by the court of the frame they are seen in, and by none where it is not known."""

    def test_each_one_is_where_their_own_frame_sees_them(self) -> None:
        court = VideoCourt(np.array([3, 4, 9]), lambda frames, pixels: pixels / 10 + frames[:, None])
        places = court.places(np.array([9, 3, 5, 3]), np.array([[50.0, 60.0], [10.0, 20.0], [1.0, 1.0], [30.0, 40.0]]))
        assert np.array_equal(places, [[14, 15], [4, 5], [np.nan, np.nan], [6, 7]], equal_nan=True)

    def test_a_still_camera_sees_the_same_court_in_every_frame(self) -> None:
        homography, inverse = _camera()
        court = still_court(homography, 3, frozenset({2}))
        there = np.array([[5.0, 3.0], [12.0, 6.0], [27.0, 14.0], [1.0, 1.0]])
        assert court.places(np.array([0, 2, 2, 3]), _to_pixels(inverse, there))[:3] == pytest.approx(there[:3])
        assert np.isnan(court.places(np.array([3]), np.array([[700.0, 500.0]]))).all()  # the video has three frames
        assert court.stretches == [range(0, 2), range(2, 3)]

    @pytest.mark.parametrize("court", [VideoCourt(), still_court(_camera()[0], 5).without([range(5)])])
    def test_without_a_court_nobody_has_a_place(self, court: VideoCourt) -> None:
        assert np.isnan(court.places(np.arange(5), np.zeros((5, 2)))).all() and court.stretches == []
        assert court.stretch_of(np.arange(5)).tolist() == [-1] * 5
        assert court.places(np.empty(0, int), np.empty((0, 2))).shape == (0, 2)


class TestStretches:
    """Within a stretch, a frame follows the one before: the same shot, and the court is known in both (#20)."""

    @pytest.mark.parametrize(("frames", "cuts", "stretches"), [
        (range(5), (), [range(0, 5)]),
        ((), (), []),
        ((3,), (), [range(3, 4)]),
        ((0, 1, 5, 6, 7), (), [range(0, 2), range(5, 8)]),
        (range(6), (4,), [range(0, 4), range(4, 6)]),
        (range(6), (0,), [range(0, 6)]),
        ((0, 1, 4, 5), (3,), [range(0, 2), range(4, 6)]),  # a cut nobody saw the court in changes nothing
        (range(6), (2, 3), [range(0, 2), range(2, 3), range(3, 6)]),
    ])
    def test_they_end_where_the_court_is_lost_and_at_the_cuts(
        self, frames: range | tuple[int, ...], cuts: tuple[int, ...], stretches: list[range]
    ) -> None:
        court = VideoCourt(np.array(frames, int), cuts=frozenset(cuts))
        assert court.stretches == stretches
        of_each = [next((i for i, run in enumerate(stretches) if frame in run), -1) for frame in range(9)]
        assert court.stretch_of(np.arange(9)).tolist() == of_each

    def test_a_replay_has_no_court_and_nobody_is_followed_across_it(self) -> None:
        """What it shows has already been counted (#19), and whoever comes after it was not there when it began."""
        court = still_court(_camera()[0], 10, frozenset({3, 7}))
        live = court.without([range(3, 7)])
        assert live.frames.tolist() == [0, 1, 2, 7, 8, 9] and live.stretches == [range(0, 3), range(7, 10)]
        assert live.cuts == court.cuts and len(court.frames) == 10 and court.without([]).stretches == court.stretches
