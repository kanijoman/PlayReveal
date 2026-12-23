"""Registering one frame against a distant one with local features (#168).

Frames are windows over a textured canvas moved by a known camera (see test_court_propagation): the
true homography between any two frames is known, however far apart they are.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from playreveal.config import CourtTrackingConfig
from playreveal.court.matching import FrameFeatures, extract_features, match_frames
from tests.unit.test_court_propagation import _H, _W, _camera, _canvas, _frame

_CFG = CourtTrackingConfig()
_CORNERS = np.array([[[0, 0]], [[_W, 0]], [[_W, _H]], [[0, _H]]], np.float64)


def _grain_canvas(seed: int) -> np.ndarray:
    return _canvas(seed)


def _moved_error(matrix: np.ndarray, first: int, second: int) -> float:
    """Worst distance (px) between where *matrix* and the true motion put the frame corners."""
    want = _camera(second) @ np.linalg.inv(_camera(first))
    got = cv2.perspectiveTransform(_CORNERS, matrix)
    return float(np.abs(got - cv2.perspectiveTransform(_CORNERS, want)).max())


def _two_frames(hall: int, graphic: int, moved_px: float) -> tuple[FrameFeatures, FrameFeatures]:
    """1500 features in each frame: points of the hall seen in both, which move; of a graphic, which do not; and others."""
    rng, count = np.random.default_rng(0), 1500
    points = rng.uniform((0, 0), (_W, _H), (count, 2)).astype(np.float32)
    points[hall : hall + graphic] = rng.uniform((240, 320), (400, 350), (graphic, 2))
    descriptors, others = rng.normal(0, 60, (2, count, 32)).astype(np.float32)
    seen_again = points.copy()
    seen_again[:hall, 0] += moved_px
    others[: hall + graphic] = descriptors[: hall + graphic]
    noise = rng.normal(0, 0.2, (count, 2)).astype(np.float32)
    return FrameFeatures(points, descriptors), FrameFeatures(seen_again + noise, others)


class TestExtractFeatures:
    def test_it_finds_features_all_over_a_textured_frame(self) -> None:
        features = extract_features(_frame(_grain_canvas(1), 0), _CFG, None)
        assert len(features.points) >= 200 and features.points.shape[1] == 2
        assert len(features.descriptors) == len(features.points)

    def test_masked_pixels_give_no_features(self) -> None:
        overlay = np.zeros((_H, _W), bool)
        overlay[:, : _W // 2] = True
        features = extract_features(_frame(_grain_canvas(2), 0), _CFG, overlay)
        assert len(features.points) > 0 and features.points[:, 0].min() >= _W // 2 - 1

    def test_a_blank_frame_has_no_features_instead_of_failing(self) -> None:
        features = extract_features(np.zeros((_H, _W), np.uint8), _CFG, None)
        assert len(features.points) == 0 and len(features.descriptors) == 0


class TestMatchFrames:
    @pytest.mark.parametrize("detector", ["sift", "orb"])
    def test_it_recovers_the_motion_between_frames_far_apart(self, detector: str) -> None:
        canvas, cfg = _grain_canvas(3), CourtTrackingConfig(feature_detector=detector)
        first, second = 0, 40  # 120 px and 160 px of pan and a 8 % zoom: no frame-to-frame step in between
        motion = match_frames(
            extract_features(_frame(canvas, first), cfg, None), extract_features(_frame(canvas, second), cfg, None), cfg
        )
        assert motion is not None and motion.inliers >= cfg.match_min_inliers
        assert _moved_error(motion.matrix, first, second) < 2.0  # px of a 640 px frame

    def test_it_gives_the_matched_points_that_agree_with_the_motion(self) -> None:
        """The camera is adjusted to the points themselves (#187): the players' own must not be among them."""
        canvas = _grain_canvas(7)
        motion = match_frames(
            extract_features(_frame(canvas, 0, players=4), _CFG, None),
            extract_features(_frame(canvas, 30, players=4), _CFG, None),
            _CFG,
        )
        assert motion is not None and motion.first.shape == motion.second.shape == (motion.inliers, 2)
        carried = cv2.perspectiveTransform(motion.first[:, None].astype(np.float64), _camera(30) @ np.linalg.inv(_camera(0)))
        assert np.abs(carried[:, 0] - motion.second).max() < _CFG.ransac_threshold_px + 1.0

    def test_players_moving_against_the_court_do_not_drag_the_match(self) -> None:
        canvas = _grain_canvas(4)
        motion = match_frames(
            extract_features(_frame(canvas, 0, players=4), _CFG, None),
            extract_features(_frame(canvas, 30, players=4), _CFG, None),
            _CFG,
        )
        assert motion is not None and _moved_error(motion.matrix, 0, 30) < 1.0

    @pytest.mark.parametrize("name", ["blank", "unrelated scene"])
    def test_it_gives_up_instead_of_inventing_a_motion(self, name: str) -> None:
        canvas = _grain_canvas(5)
        other = np.zeros((_H, _W), np.uint8) if name == "blank" else _frame(_grain_canvas(99), 5)
        assert match_frames(extract_features(_frame(canvas, 0), _CFG, None), extract_features(other, _CFG, None), _CFG) is None

    @pytest.mark.parametrize(("name", "hall", "graphic", "moved_px"), [
        ("the score of the broadcast", 60, 90, 150.0),
        ("a camera that did not move", 600, 90, 0.0),
    ])
    def test_a_burnt_in_graphic_does_not_say_how_the_camera_moved_regression(
        self, name: str, hall: int, graphic: int, moved_px: float
    ) -> None:
        """zamora-domusa-1 (#187): 16 s have too few views to find the graphics, and 90 points of the score outvoted
        the 60 of the hall that two frames had in common: 16 degrees apart, they were taken for the same view."""
        motion = match_frames(*_two_frames(hall, graphic, moved_px), _CFG)
        assert motion is not None and motion.inliers >= hall
        assert np.median(motion.second - motion.first, axis=0) == pytest.approx([moved_px, 0.0], abs=0.5)

    def test_a_burnt_in_graphic_alone_is_no_motion(self) -> None:
        assert match_frames(*_two_frames(0, 90, 150.0), _CFG) is None

    def test_it_is_deterministic(self) -> None:
        canvas = _grain_canvas(6)
        a, b = extract_features(_frame(canvas, 0), _CFG, None), extract_features(_frame(canvas, 12), _CFG, None)
        first, second = match_frames(a, b, _CFG), match_frames(a, b, _CFG)
        assert first is not None and second is not None and np.array_equal(first.matrix, second.matrix)
