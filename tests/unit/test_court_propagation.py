"""Court homography propagation between frames (#20): motion, shot cuts and the chain from an anchor.

Frames are windows over one textured canvas moved by a known camera, so the true motion between two
frames (and the true image -> court homography of each) is known exactly. Moving players and a cut to
another scene are drawn on top, the two things that break feature tracking on a real broadcast.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from playreveal.config import CourtTrackingConfig
from playreveal.court.propagation import estimate_motion, is_shot_cut, propagate

_W, _H = 640, 360
_M_PER_PX = 0.03  # canvas pixel -> court metre; the frame then sees 19 x 11 m of court
_CFG = CourtTrackingConfig()


def _canvas(seed: int) -> np.ndarray:
    """A court-sized grey canvas with enough blobs and lines to give corners everywhere."""
    rng = np.random.default_rng(seed)
    canvas = np.full((900, 1600), 128, np.uint8)
    for _ in range(400):
        x, y = int(rng.integers(0, 1600)), int(rng.integers(0, 900))
        shade = int(rng.integers(20, 235))
        if rng.random() < 0.5:
            cv2.rectangle(canvas, (x, y), (x + int(rng.integers(8, 60)), y + int(rng.integers(8, 60))), shade, -1)
        else:
            cv2.circle(canvas, (x, y), int(rng.integers(5, 30)), shade, -1)
    return cv2.GaussianBlur(canvas, (3, 3), 0)


def _camera(t: int) -> np.ndarray:
    """Canvas -> frame pixels at step *t*: a pan of 3 px and 4 px per frame with a slow zoom-in."""
    zoom = 1.0 + 0.002 * t
    return np.array([[zoom, 0, 100 - 3.0 * t], [0, zoom, 80 - 4.0 * t], [0, 0, 1]])


def _frame(canvas: np.ndarray, t: int, *, players: int = 0) -> np.ndarray:
    frame = cv2.warpPerspective(canvas, _camera(t), (_W, _H))
    for k in range(players):  # dark blobs that move against the court, like players
        cv2.rectangle(frame, (60 + 90 * k + 7 * t, 120 + 9 * t % 150), (95 + 90 * k + 7 * t, 200 + 9 * t % 150), 15, -1)
    return frame


def _truth(t: int) -> np.ndarray:
    """True image -> court homography of frame *t*."""
    canvas_to_court = np.array([[_M_PER_PX, 0, 3.0], [0, _M_PER_PX, 1.0], [0, 0, 1.0]])  # near the corner
    return canvas_to_court @ np.linalg.inv(_camera(t))


def _court_error_m(matrix: np.ndarray, t: int) -> float:
    """Worst distance (m) between where two homographies put a grid of pixels."""
    grid = np.array([[u, v] for u in (50, 320, 590) for v in (40, 180, 320)], np.float64)[:, None, :]
    got = cv2.perspectiveTransform(grid, matrix)[:, 0, :]
    want = cv2.perspectiveTransform(grid, _truth(t))[:, 0, :]
    return float(np.linalg.norm(got - want, axis=1).max())


class TestEstimateMotion:
    def test_it_recovers_the_known_motion_between_two_frames(self) -> None:
        canvas = _canvas(1)
        motion = estimate_motion(_frame(canvas, 0), _frame(canvas, 1), _CFG)
        assert motion is not None
        want = _camera(1) @ np.linalg.inv(_camera(0))
        corners = np.array([[[0, 0]], [[_W, 0]], [[_W, _H]], [[0, _H]]], np.float64)
        moved = cv2.perspectiveTransform(corners, motion.matrix)
        assert np.abs(moved - cv2.perspectiveTransform(corners, want)).max() < 0.5

    def test_players_moving_against_the_court_do_not_drag_the_estimate(self) -> None:
        canvas = _canvas(2)
        motion = estimate_motion(_frame(canvas, 0, players=4), _frame(canvas, 1, players=4), _CFG)
        assert motion is not None
        want = _camera(1) @ np.linalg.inv(_camera(0))
        point = np.array([[[320.0, 180.0]]])
        error = np.abs(cv2.perspectiveTransform(point, motion.matrix) - cv2.perspectiveTransform(point, want)).max()
        assert error < 1.0

    @pytest.mark.parametrize("name", ["blank", "unrelated scene"])
    def test_it_gives_up_instead_of_inventing_a_motion(self, name: str) -> None:
        canvas = _canvas(3)
        other = np.zeros((_H, _W), np.uint8) if name == "blank" else _frame(_canvas(99), 5)
        assert estimate_motion(_frame(canvas, 0), other, _CFG) is None


class TestShotCut:
    def test_the_next_frame_of_the_same_scene_is_not_a_cut(self) -> None:
        canvas = _canvas(4)
        assert not is_shot_cut(_frame(canvas, 0), _frame(canvas, 1), _CFG)

    def test_another_scene_is_a_cut(self) -> None:
        dark = np.full((_H, _W), 30, np.uint8)
        assert is_shot_cut(_frame(_canvas(5), 0), dark, _CFG)


class TestPropagate:
    def test_the_court_stays_registered_along_a_pan_and_zoom(self) -> None:
        canvas = _canvas(6)
        frames = [(10 + t, _frame(canvas, t, players=3)) for t in range(25)]
        result = propagate(_truth(0), frames, _CFG)
        assert sorted(result) == [10 + t for t in range(25)]
        assert _court_error_m(result[10 + 24], 24) < 0.08  # 2.5 px of canvas

    def test_it_goes_backwards_when_the_frames_are_given_in_reverse(self) -> None:
        canvas = _canvas(7)
        frames = [(20 - t, _frame(canvas, 10 - t)) for t in range(11)]  # frame 20 is camera step 10
        result = propagate(_truth(10), frames, _CFG)
        assert _court_error_m(result[10], 0) < 0.08

    def test_it_stops_at_a_cut_and_does_not_carry_the_court_to_another_scene_regression(self) -> None:
        """A replay or camera switch has nothing in common with the anchor: projecting it would put
        the court where it is not (every later frame would be wrong, with no warning)."""
        first, second = _canvas(8), _canvas(77)
        frames = [(t, _frame(first, t)) for t in range(6)] + [(6 + t, _frame(second, t)) for t in range(6)]
        result = propagate(_truth(0), frames, _CFG)
        assert sorted(result) == list(range(6))

    def test_the_anchor_alone_returns_just_the_anchor(self) -> None:
        canvas = _canvas(9)
        result = propagate(_truth(0), [(5, _frame(canvas, 0))], _CFG)
        assert list(result) == [5] and np.allclose(result[5], _truth(0))

    def test_no_frames_return_nothing(self) -> None:
        assert propagate(_truth(0), [], _CFG) == {}

    def test_the_input_homography_is_not_modified(self) -> None:
        canvas = _canvas(10)
        anchor = _truth(0)
        before = anchor.copy()
        propagate(anchor, [(t, _frame(canvas, t)) for t in range(4)], _CFG)
        assert np.array_equal(anchor, before)

    def test_it_is_deterministic(self) -> None:
        canvas = _canvas(11)
        frames = [(t, _frame(canvas, t, players=2)) for t in range(8)]
        first, second = propagate(_truth(0), frames, _CFG), propagate(_truth(0), frames, _CFG)
        assert all(np.array_equal(first[k], second[k]) for k in first)
