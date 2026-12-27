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
from playreveal.court.overlay import static_overlay_mask
from playreveal.court.propagation import (
    _keep_recent,
    estimate_motion,
    is_shot_cut,
    propagate,
    shot_starts,
)

_W, _H = 640, 360
_M_PER_PX = 0.03  # canvas pixel -> court metre; the frame then sees 19 x 11 m of court
_CFG = CourtTrackingConfig()


def _canvas(seed: int, *, grain: float = 15.0) -> np.ndarray:
    """A court-sized grey canvas with enough blobs and lines to give corners everywhere.

    It is darker towards one corner, as a hall has dark stands and a light floor. *grain* (grey levels) adds
    noise: no flat patch is left.
    """
    rng = np.random.default_rng(seed)
    canvas = np.full((900, 1600), 128, np.uint8)
    for _ in range(400):
        x, y = int(rng.integers(0, 1600)), int(rng.integers(0, 900))
        shade = int(rng.integers(20, 235))
        if rng.random() < 0.5:
            cv2.rectangle(canvas, (x, y), (x + int(rng.integers(8, 60)), y + int(rng.integers(8, 60))), shade, -1)
        else:
            cv2.circle(canvas, (x, y), int(rng.integers(5, 30)), shade, -1)
    shade = np.linspace(-30, 30, 1600)[None, :] + np.linspace(-30, 30, 900)[:, None]
    canvas = np.clip(canvas + shade + rng.normal(0, grain, canvas.shape), 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(canvas, (3, 3), 0)


def _camera(t: int, speed: float = 1.0) -> np.ndarray:
    """Canvas -> frame pixels at step *t*: a pan of 3 px and 4 px per frame (times *speed*) and a slow zoom-in."""
    zoom = 1.0 + 0.002 * t * speed
    return np.array([[zoom, 0, 100 - 3.0 * speed * t], [0, zoom, 80 - 4.0 * speed * t], [0, 0, 1]])


def _frame(canvas: np.ndarray, t: int, *, players: int = 0, speed: float = 1.0) -> np.ndarray:
    frame = cv2.warpPerspective(canvas, _camera(t, speed), (_W, _H))
    for k in range(players):  # dark blobs that move against the court, like players
        px, py = int(7 * t), int(9 * t) % 150
        cv2.rectangle(frame, (60 + 90 * k + px, 120 + py), (95 + 90 * k + px, 200 + py), 15, -1)
    return frame


def _truth(t: int, speed: float = 1.0) -> np.ndarray:
    """True image -> court homography of frame *t*."""
    canvas_to_court = np.array([[_M_PER_PX, 0, 3.0], [0, _M_PER_PX, 1.0], [0, 0, 1.0]])  # near the corner
    return canvas_to_court @ np.linalg.inv(_camera(t, speed))


def _broadcast_graphics(frame: np.ndarray) -> np.ndarray:
    """A score bar and a logo burnt into the picture: dense corners that never move with the camera."""
    out = frame.copy()
    for x0, y0, x1, y1, cell in ((0, 300, _W, 350, 4), (20, 15, 100, 45, 5)):
        for y in range(y0, y1, cell):
            for x in range(x0, x1, cell):
                out[y : y + cell, x : x + cell] = 245 if ((x - x0) // cell + (y - y0) // cell) % 2 else 10
    return out


def _court_error_m(matrix: np.ndarray, t: int, speed: float = 1.0) -> float:
    """Worst distance (m) between where two homographies put a grid of pixels."""
    grid = np.array([[u, v] for u in (50, 320, 590) for v in (40, 180, 320)], np.float64)[:, None, :]
    got = cv2.perspectiveTransform(grid, matrix)[:, 0, :]
    want = cv2.perspectiveTransform(grid, _truth(t, speed))[:, 0, :]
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
        assert is_shot_cut(_frame(_canvas(5), 34), _frame(_canvas(50), 34)[::-1], _CFG)

    def test_another_view_with_the_same_greys_is_a_cut_regression(self) -> None:
        """Two shots of one hall (#193): the histograms, all that was looked at, are the same. In four and a half
        minutes of a match six such cuts went by, and the camera travelled for metres from one shot to the next."""
        here = _frame(_canvas(5), 0)
        assert is_shot_cut(here, np.fliplr(here), _CFG)

    def test_a_graphic_that_wipes_the_shot_is_a_cut_regression(self) -> None:
        """A band of one colour crosses the picture and leaves the replay behind it (#180). It takes a second, so the
        histograms of two frames in a row never told, and the shot went on into the replay."""
        live = _frame(_canvas(5), 0)
        replay = np.fliplr(live)
        rows, columns = np.mgrid[0:_H, 0:_W]
        along = (columns / _W + rows / _H) / 2  # 0 in the top left corner, 1 in the opposite one
        wipe = [np.where(along < front - 0.6, replay, np.where(along < front, 150, live)).astype(np.uint8)
                for front in np.linspace(0, 1.6, 20)]
        assert any(is_shot_cut(before, after, _CFG) for before, after in zip(wipe, wipe[1:], strict=False))

    def test_a_translucent_table_over_the_shot_is_not_a_cut_regression(self) -> None:
        """The statistics that come and go over the hall at the break changed the histogram, and passed for cuts."""
        here = _frame(_canvas(6), 0)
        covered = here.copy()
        covered[30:330, 60:580] = np.round(0.7 * covered[30:330, 60:580] + 0.3 * 235)
        assert not is_shot_cut(here, covered, _CFG)

    def test_a_black_picture_is_another_shot_only_the_first_time(self) -> None:
        hall, black = _frame(_canvas(5), 0), np.zeros((_H, _W), np.uint8)
        assert is_shot_cut(hall, black, _CFG) and is_shot_cut(black, hall, _CFG)
        assert not is_shot_cut(black, black, _CFG)

    def test_the_shots_of_a_video_start_at_its_cuts(self) -> None:
        here = [_frame(_canvas(5), t) for t in range(5)]
        video = [*here[:4], *map(np.fliplr, here[:3]), here[4]]
        assert list(shot_starts(video, _CFG)) == [4, 7]
        assert list(shot_starts(iter(here), _CFG)) == list(shot_starts([], _CFG)) == []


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


class TestBurntInGraphics:
    """Graphics fixed on the screen look like a motionless scene to the feature tracker (#164; the mask, in test_court_overlay)."""

    _SLOW = 0.3  # px per frame: under the RANSAC threshold, so the graphics pass as inliers of the court motion

    def _clip(self, n: int = 24, *, speed: float = 1.0) -> list[np.ndarray]:
        canvas = _canvas(12, grain=0.0)  # flat patches: the graphics are what the tracker sees most of
        return [_broadcast_graphics(_frame(canvas, t, players=2, speed=speed)) for t in range(n)]

    def test_graphics_do_not_hold_back_the_motion_estimate_regression(self) -> None:
        """Symptom: on a slow pan the court registration lagged behind (up to 2 m on zamora-domusa-1).
        The fixed corners of the logo and the score bar vote for no motion and drag the estimate."""
        grays = self._clip(speed=self._SLOW)
        mask = static_overlay_mask(self._clip(), _CFG)  # what the whole pan of the clip shows
        want = _camera(1, self._SLOW) @ np.linalg.inv(_camera(0, self._SLOW))
        corners = np.array([[[0, 0]], [[_W, 0]], [[_W, _H]], [[0, _H]]], np.float64)

        def error(overlay: np.ndarray | None) -> float:
            motion = estimate_motion(grays[0], grays[1], _CFG, overlay)
            assert motion is not None
            return float(np.abs(cv2.perspectiveTransform(corners, motion.matrix) - cv2.perspectiveTransform(corners, want)).max())

        assert error(None) > 0.1 > error(mask)

    def test_the_court_stays_registered_along_a_slow_pan_with_graphics_regression(self) -> None:
        grays = self._clip(speed=self._SLOW)
        mask = static_overlay_mask(self._clip(), _CFG)
        frames = list(enumerate(grays))
        chained = CourtTrackingConfig(use_keyframes=False)  # the optical-flow chain is what the graphics drag
        drifted = propagate(_truth(0, self._SLOW), frames, chained)
        held = propagate(_truth(0, self._SLOW), frames, chained, mask)
        assert _court_error_m(drifted[23], 23, self._SLOW) > 0.5  # what the graphics did: 1 m
        assert sorted(held) == list(range(24))
        assert _court_error_m(held[23], 23, self._SLOW) < 0.15  # the players still add a little

    def test_a_mask_of_another_size_is_refused(self) -> None:
        canvas = _canvas(14)
        with pytest.raises(ValueError, match="mask"):
            estimate_motion(_frame(canvas, 0), _frame(canvas, 1), _CFG, np.zeros((10, 10), bool))


class TestKeyframeRegistration:
    """Each frame is registered against the anchor or a recent keyframe, not chained from its neighbour (#168)."""

    def _long_pan(self, n: int = 90, *, speed: float = 0.5) -> list[tuple[int, np.ndarray]]:
        canvas = _canvas(20)
        return [(t, _frame(canvas, t, players=3, speed=speed)) for t in range(n)]

    def test_the_error_does_not_pile_up_with_the_distance_from_the_anchor_regression(self) -> None:
        """Symptom: ~1 cm of error per frame chained (0.6 m at 55 frames on zamora-domusa-1)."""
        frames = self._long_pan()
        result = propagate(_truth(0, 0.5), frames, _CFG)
        assert sorted(result) == list(range(90))
        errors = [_court_error_m(result[t], t, 0.5) for t in (10, 30, 60, 89)]
        assert max(errors) < 0.04  # 1.3 canvas px, at 89 frames as at 10

    def test_chaining_neighbours_is_the_fallback_when_keyframes_are_off(self) -> None:
        frames = self._long_pan(12)
        chained = propagate(_truth(0, 0.5), frames, CourtTrackingConfig(use_keyframes=False))
        assert sorted(chained) == list(range(12)) and _court_error_m(chained[11], 11, 0.5) < 0.08

    def test_a_frame_the_features_cannot_place_is_followed_by_optical_flow(self) -> None:
        """A smooth gradient with a few crisp squares: too little texture for SIFT matches, enough for flow."""
        frames = []
        for t in range(6):
            base = np.tile(np.linspace(40, 200, _W, dtype=np.uint8), (_H, 1))
            canvas = np.pad(base, ((0, 400), (0, 700)), mode="edge")
            for x in range(40, 1000, 110):
                for y in range(30, 600, 100):
                    cv2.rectangle(canvas, (x, y), (x + 40, y + 40), 250, -1)
            frames.append((t, cv2.warpPerspective(canvas, _camera(t, 0.3), (_W, _H))))
        strict = CourtTrackingConfig(match_min_inliers=10_000)  # features never trusted: flow decides
        result = propagate(_truth(0, 0.3), frames, strict)
        assert sorted(result) == list(range(6)) and _court_error_m(result[5], 5, 0.3) < 0.1

    def test_the_new_keyframes_extend_the_reach_when_the_view_moves_on(self) -> None:
        """The camera ends 390 px right and 520 px down from the anchor view (a frame is 640 x 360): nothing of
        it is left to match, the latest keyframes carry the court."""
        canvas = _canvas(21)
        frames = [(t, _frame(canvas, t)) for t in range(130)]
        result = propagate(_truth(0), frames, _CFG)
        assert sorted(result) == list(range(130)) and _court_error_m(result[129], 129) < 0.1


class TestKeepRecent:
    """The keyframes that can still be matched are the anchor and the latest few: the rest are dropped."""

    @pytest.mark.parametrize(
        ("count", "window", "kept"),
        [(1, 4, [0]), (4, 4, [0, 1, 2, 3]), (5, 4, [0, 2, 3, 4]), (30, 4, [0, 27, 28, 29]), (9, 1, [0])],
    )
    def test_it_keeps_the_anchor_and_the_latest_window_minus_one(self, count: int, window: int, kept: list[int]) -> None:
        keyframes = list(range(count))
        assert _keep_recent(keyframes, window) == kept

    def test_it_does_not_modify_the_input(self) -> None:
        keyframes = list(range(10))
        _keep_recent(keyframes, 3)
        assert keyframes == list(range(10))
