"""Automatic anchor of a shot (#175): keypoints pooled through the shot's registration, then fitted
to the court lines. The camera is the panning, zooming one of test_court_propagation, whose true
homography is known for every frame."""

from __future__ import annotations

import math

import numpy as np
import pytest

from playreveal.config import AutoAnchorConfig, CourtLineFitConfig, CourtTrackingConfig
from playreveal.court.auto_anchor import (
    Shot,
    calibrate_shot,
    has_well_spread_quad,
    plan_shots,
    pooled_homography,
    register_shot,
    sample_frames,
)
from playreveal.court.court_lines import render_line_classes
from playreveal.court.landmarks import COURT_LANDMARKS, LANDMARKS_BY_ID
from playreveal.court.line_fit import LineMaps, distance_maps
from tests.unit.test_court_propagation import _H, _W, _canvas, _frame, _truth

_TRACK = CourtTrackingConfig()
_AUTO = AutoAnchorConfig()
_FIT = CourtLineFitConfig()
_SHOT = Shot(start=1, end=9, reference=5)


def _shift(dx: float, dy: float) -> np.ndarray:
    return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]])


def _keypoints(image_to_court: np.ndarray) -> dict[str, tuple[float, float]]:
    """Landmarks in the frame as a homography sees them (a biased one plays a biased keypoint model)."""
    to_pixels = np.linalg.inv(image_to_court)
    out = {}
    for lm in COURT_LANDMARKS:
        u, v, w = to_pixels @ np.array([lm.x_m, lm.y_m, 1.0])
        if w > 0 and 0 <= u / w < _W and 0 <= v / w < _H:
            out[lm.id] = (u / w, v / w)
    return out


def _error_m(image_to_court: np.ndarray, t: int) -> float:
    errors = []
    for lid, (u, v) in _keypoints(_truth(t)).items():
        x, y, w = image_to_court @ np.array([u, v, 1.0])
        errors.append(math.dist((x / w, y / w), (LANDMARKS_BY_ID[lid].x_m, LANDMARKS_BY_ID[lid].y_m)))
    return float(np.mean(errors))


def _maps(t: int) -> LineMaps:
    labels = render_line_classes(np.linalg.inv(_truth(t)), (_H, _W), thickness=3)
    return LineMaps(distance=distance_maps(labels), scale=1.0)


@pytest.fixture(scope="module")
def grays() -> list[np.ndarray]:
    canvas = _canvas(7)
    return [_frame(canvas, t) for t in range(9)]  # frame k is camera step k - 1


class TestPlan:
    def test_shots_between_cuts_with_the_middle_frame_as_reference(self) -> None:
        assert plan_shots(100, [40, 70]) == [Shot(1, 39, 20), Shot(40, 69, 54), Shot(70, 100, 85)]

    def test_sampled_frames_cover_each_shot_and_its_reference(self) -> None:
        frames = sample_frames([Shot(1, 12, 6), Shot(13, 14, 13)], step=5)
        assert frames == {1, 6, 11, 13}


class TestWellSpread:
    def test_repeated_points_on_a_line_are_not_spread(self) -> None:
        line = np.array([[0.0, y] for y in (0.0, 0.9, 5.05, 9.95)] * 50)
        assert not has_well_spread_quad(line, 1.0)

    def test_a_quad_among_many_repeats(self) -> None:
        court = np.array([[0.0, 0.0], [14.0, 0.0], [14.0, 15.0], [0.0, 15.0]] * 100)
        assert has_well_spread_quad(court, 1.0)


class TestRegisterShot:
    def test_every_frame_maps_onto_the_reference(self, grays: list[np.ndarray]) -> None:
        registrations = register_shot(grays, _SHOT, _TRACK, None)
        assert set(registrations) == set(range(1, 10))
        for frame, matrix in registrations.items():
            # through the registration, frame pixels land where the reference frame sees the same court
            assert _error_m(_truth(4) @ matrix, frame - 1) < 0.05


class TestPooledHomography:
    def test_pools_the_frames_of_the_shot(self, grays: list[np.ndarray]) -> None:
        registrations = register_shot(grays, _SHOT, _TRACK, None)
        keypoints = {f: _keypoints(_truth(f - 1)) for f in (1, 5, 9)}
        pooled = pooled_homography(keypoints, registrations, _AUTO, _TRACK)
        assert pooled is not None
        assert _error_m(pooled, 4) < 0.05

    def test_a_wrong_landmark_is_outvoted(self, grays: list[np.ndarray]) -> None:
        registrations = register_shot(grays, _SHOT, _TRACK, None)
        keypoints = {f: _keypoints(_truth(f - 1)) for f in (1, 5, 9)}
        first = next(iter(keypoints[5]))
        keypoints[5][first] = (keypoints[5][first][0] + 120, keypoints[5][first][1] + 60)
        pooled = pooled_homography(keypoints, registrations, _AUTO, _TRACK)
        assert pooled is not None
        assert _error_m(pooled, 4) < 0.05

    def test_too_few_points(self, grays: list[np.ndarray]) -> None:
        registrations = register_shot(grays, _SHOT, _TRACK, None)
        few = {5: dict(list(_keypoints(_truth(4)).items())[:3])}
        assert pooled_homography(few, registrations, _AUTO, _TRACK) is None

    def test_frames_without_registration_are_ignored(self) -> None:
        keypoints = {5: _keypoints(_truth(4))}
        assert pooled_homography(keypoints, {}, _AUTO, _TRACK) is None


class TestCalibrateShot:
    def test_a_biased_keypoint_model_is_corrected_by_the_lines(self, grays: list[np.ndarray]) -> None:
        registrations = register_shot(grays, _SHOT, _TRACK, None)
        biased = {f: _keypoints(_shift(1.0, -0.8) @ _truth(f - 1)) for f in (1, 5, 9)}
        result = calibrate_shot(_SHOT, registrations, biased, _maps(4), 1.0, None, _AUTO, _FIT, _TRACK)
        assert result is not None
        assert result.score > 0.8
        assert set(result.homographies) == set(range(1, 10))
        assert max(_error_m(m, f - 1) for f, m in result.homographies.items()) < 0.1

    def test_works_at_the_analysis_scale(self, grays: list[np.ndarray]) -> None:
        """Registrations and grey frames at half the real size; keypoints and line maps in real pixels."""
        import cv2

        half = [cv2.resize(g, (_W // 2, _H // 2), interpolation=cv2.INTER_AREA) for g in grays]
        registrations = register_shot(half, _SHOT, _TRACK, None)
        keypoints = {f: _keypoints(_shift(0.6, 0.0) @ _truth(f - 1)) for f in (1, 5, 9)}
        result = calibrate_shot(_SHOT, registrations, keypoints, _maps(4), 0.5, None, _AUTO, _FIT, _TRACK)
        assert result is not None
        to_full = np.diag([0.5, 0.5, 1.0])  # analysis -> court, then real pixels -> analysis
        assert max(_error_m(m @ to_full, f - 1) for f, m in result.homographies.items()) < 0.15

    def test_no_keypoints_no_calibration(self, grays: list[np.ndarray]) -> None:
        registrations = register_shot(grays, _SHOT, _TRACK, None)
        assert calibrate_shot(_SHOT, registrations, {}, _maps(4), 1.0, None, _AUTO, _FIT, _TRACK) is None
