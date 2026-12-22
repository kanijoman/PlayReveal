"""Court line template and the fit of a homography against per-class line maps (#172)."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from playreveal.config import CourtLineFitConfig
from playreveal.court.court_lines import (
    LINE_CLASSES,
    line_polylines,
    line_template,
    render_line_classes,
)
from playreveal.court.landmarks import LANDMARKS_BY_ID
from playreveal.court.line_fit import LineMaps, distance_maps, fit_to_lines, fit_to_lines_multistart

SHAPE = (540, 960)
# A broadcast-like view of the whole court: court corners -> image pixels (a perspective trapezoid).
_COURT_CORNERS = np.float32([[0, 0], [28, 0], [28, 15], [0, 15]])
_IMAGE_CORNERS = np.float32([[-260, 520], [1220, 520], [860, 130], [100, 130]])
COURT_TO_IMAGE = cv2.getPerspectiveTransform(_COURT_CORNERS, _IMAGE_CORNERS).astype(np.float64)
IMAGE_TO_COURT = np.linalg.inv(COURT_TO_IMAGE)
CHECK_POINTS = ("m_c", "ft_l_t", "ft_r_b", "3p_l_c", "3p_r_c", "c_bl", "c_tr", "cc_t")


def _shifted(image_to_court: np.ndarray, dx_m: float, dy_m: float) -> np.ndarray:
    """The same view with the court frame moved by (dx, dy) metres: a systematic offset."""
    return np.array([[1, 0, dx_m], [0, 1, dy_m], [0, 0, 1.0]]) @ image_to_court


def _close_camera() -> np.ndarray:
    """Court -> image of a pinhole camera 5 m up beside the near sideline, looking at the right basket."""
    centre, target = np.array([19.0, -2.0, 5.0]), np.array([26.0, 7.5, 0.0])
    forward = (target - centre) / np.linalg.norm(target - centre)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    rotation = np.stack([right, np.cross(forward, right), forward])
    intrinsics = np.array([[700.0, 0, SHAPE[1] / 2], [0, 700.0, SHAPE[0] / 2], [0, 0, 1]])
    return intrinsics @ np.c_[rotation[:, 0], rotation[:, 1], -rotation @ centre]


def _error_m(image_to_court: np.ndarray, court_to_image: np.ndarray = COURT_TO_IMAGE) -> float:
    """Mean distance (m) between landmarks seen through the true view and mapped back with H."""
    errors = []
    for lid in CHECK_POINTS:
        lm = LANDMARKS_BY_ID[lid]
        px = court_to_image @ np.array([lm.x_m, lm.y_m, 1.0])
        if px[2] <= 0:
            continue  # behind the camera: not seen
        court = image_to_court @ px
        errors.append(math.dist(court[:2] / court[2], (lm.x_m, lm.y_m)))
    return float(np.mean(errors))


@pytest.fixture(scope="module")
def maps() -> LineMaps:
    labels = render_line_classes(COURT_TO_IMAGE, SHAPE, thickness=3)
    return LineMaps(distance=distance_maps(labels), scale=1.0)


class TestLineTemplate:
    def test_every_class_has_markings(self) -> None:
        classes = {cls for cls, _ in line_polylines(0.1)}
        assert classes == set(range(1, len(LINE_CLASSES)))

    @pytest.mark.parametrize(
        ("landmark", "cls"),
        [("m_bl", 3), ("m_br", 3), ("c_bl", 1), ("c_tr", 2), ("ft_l_b", 5), ("cc_t", 4), ("3p_l_c", 7), ("3p_r_t", 7)],
    )
    def test_landmarks_lie_on_their_line(self, landmark: str, cls: int) -> None:
        lm = LANDMARKS_BY_ID[landmark]
        points, _, classes = line_template(0.05)
        nearest = np.min(np.hypot(points[classes == cls, 0] - lm.x_m, points[classes == cls, 1] - lm.y_m))
        assert nearest < 0.05

    def test_three_point_corner_line_meets_the_arc(self) -> None:
        """The corner segment ends where the 6.75 m arc around the hoop starts (0.90 m from the sideline)."""
        points, _, classes = line_template(0.02)
        tp = points[classes == 7]
        on_corner = tp[np.isclose(tp[:, 1], 0.90) & (tp[:, 0] < 14)]
        end = on_corner[np.argmax(on_corner[:, 0])]
        assert math.dist(end, (1.575, 7.5)) == pytest.approx(6.75, abs=0.03)

    def test_tangents_are_unit_vectors(self) -> None:
        _, tangents, _ = line_template(0.1)
        assert np.allclose(np.linalg.norm(tangents, axis=1), 1.0)

    def test_rendering_draws_only_inside_the_image(self) -> None:
        labels = render_line_classes(COURT_TO_IMAGE, SHAPE, thickness=3)
        assert labels.shape == SHAPE
        assert set(np.unique(labels)) <= set(range(len(LINE_CLASSES)))
        assert (labels == 3).any()  # the halfway line is in view


class TestDistanceMaps:
    def test_zero_on_the_class_and_growing_away(self) -> None:
        labels = np.zeros((20, 30), np.uint8)
        labels[10, :] = 2
        dist = distance_maps(labels)
        assert dist.shape == (len(LINE_CLASSES) - 1, 20, 30)
        assert dist.dtype == np.float64
        assert dist[1, 10, 5] == 0.0
        assert dist[1, 15, 5] == pytest.approx(5.0, abs=0.5)

    def test_absent_class_is_far_everywhere(self) -> None:
        dist = distance_maps(np.zeros((10, 10), np.uint8))
        assert (dist >= 10).all()


class TestFitToLines:
    @pytest.mark.parametrize(("dx", "dy"), [(1.0, 0.0), (0.0, -1.0), (1.5, 1.0)])
    def test_recovers_a_systematic_offset(self, maps: LineMaps, dx: float, dy: float) -> None:
        start = _shifted(IMAGE_TO_COURT, dx, dy)
        fit = fit_to_lines(start, maps, CourtLineFitConfig())
        assert fit is not None
        assert _error_m(start) > 0.9
        assert _error_m(fit.homography) < 0.1
        assert fit.score > 0.8

    def test_keeps_a_correct_calibration(self, maps: LineMaps) -> None:
        fit = fit_to_lines(IMAGE_TO_COURT, maps, CourtLineFitConfig())
        assert fit is not None
        # The far side is ≈ 27 px/m here and a 3-px band has distance 0 across: 1-2 px ≈ 4-8 cm.
        assert _error_m(fit.homography) < 0.1

    def test_works_in_full_resolution_pixels(self) -> None:
        """Maps at half the resolution: the fitted H still maps full-resolution pixels to the court."""
        half = cv2.getPerspectiveTransform(_COURT_CORNERS, _IMAGE_CORNERS * 0.5).astype(np.float64)
        maps_half = LineMaps(distance=distance_maps(render_line_classes(half, (270, 480), 2)), scale=0.5)
        fit = fit_to_lines(_shifted(IMAGE_TO_COURT, 1.0, 0.0), maps_half, CourtLineFitConfig())
        assert fit is not None
        assert _error_m(fit.homography) < 0.15

    def test_does_not_change_the_input(self, maps: LineMaps) -> None:
        start = _shifted(IMAGE_TO_COURT, 1.0, 0.0)
        before = start.copy()
        fit_to_lines(start, maps, CourtLineFitConfig())
        assert np.array_equal(start, before)

    def test_no_fit_when_the_court_is_out_of_view(self, maps: LineMaps) -> None:
        away = _shifted(IMAGE_TO_COURT, 200.0, 200.0)
        assert fit_to_lines(away, maps, CourtLineFitConfig()) is None

    def test_points_under_the_overlay_are_not_used(self, maps: LineMaps) -> None:
        overlay = np.zeros(SHAPE, np.uint8)
        overlay[:, : SHAPE[1] // 2] = 1
        full = fit_to_lines(IMAGE_TO_COURT, maps, CourtLineFitConfig())
        masked = fit_to_lines(IMAGE_TO_COURT, maps, CourtLineFitConfig(), overlay=overlay)
        assert full is not None and masked is not None
        assert masked.visible_points < full.visible_points * 0.7

    def test_probability_pulls_to_the_centre_of_a_thick_band(self) -> None:
        """A thick predicted band has distance 0 across its width; its probability peaks on the line."""
        labels = render_line_classes(COURT_TO_IMAGE, SHAPE, thickness=9)
        thin = render_line_classes(COURT_TO_IMAGE, SHAPE, thickness=1)
        prob = np.stack([cv2.GaussianBlur((thin == c).astype(np.float64), (0, 0), 2.0) for c in range(1, 8)])
        prob /= np.maximum(prob.max(axis=(1, 2), keepdims=True), 1e-9)
        banded = LineMaps(distance=distance_maps(labels), scale=1.0, probability=prob)
        fit = fit_to_lines(_shifted(IMAGE_TO_COURT, 0.15, 0.1), banded, CourtLineFitConfig())
        assert fit is not None
        assert _error_m(fit.homography) < 0.08


class TestFitRegressions:
    def test_sign_flipped_homography_regression(self, maps: LineMaps) -> None:
        """A homography is defined up to scale, sign included: its inverse can give w < 0 for every
        visible point, which made every template point look 'behind the camera' and the fit return
        nothing. The sign is normalised on the image centre."""
        fit = fit_to_lines(-_shifted(IMAGE_TO_COURT, 1.0, 0.0), maps, CourtLineFitConfig())
        assert fit is not None
        assert _error_m(fit.homography) < 0.1

    def test_float32_maps_still_move_regression(self, maps: LineMaps) -> None:
        """float32 distance maps (and cv2.getPerspectiveTransform) swallowed SciPy's 1e-8 finite-difference
        step: the Jacobian was zero and the fit returned its start unchanged. Maps are taken as float64
        and the Jacobian uses a pixel-sized step."""
        maps32 = LineMaps(distance=maps.distance.astype(np.float32), scale=1.0)
        fit = fit_to_lines(_shifted(IMAGE_TO_COURT, 1.0, 0.0), maps32, CourtLineFitConfig())
        assert fit is not None
        assert _error_m(fit.homography) < 0.1

    def test_court_origin_behind_the_camera_regression(self) -> None:
        """A close camera turned to the far basket has the court origin behind it. Rebuilding each
        candidate from the corners fixed h33 = 1, which flipped the sign of every visible depth: all
        residuals became the cap and the fit never moved from its start. Candidates are now oriented
        on the visible template points."""
        truth = _close_camera()
        assert (truth @ np.array([0.0, 0.0, 1.0]))[2] < 0  # the origin is behind the camera
        maps = LineMaps(distance=distance_maps(render_line_classes(truth, SHAPE, thickness=3)), scale=1.0)
        start = _shifted(np.linalg.inv(truth), 0.4, 0.3)
        fit = fit_to_lines(start, maps, CourtLineFitConfig())
        assert fit is not None
        assert _error_m(fit.homography, truth) < 0.1


class TestMultistart:
    def test_far_start_is_recovered_by_another_start(self, maps: LineMaps) -> None:
        cfg = CourtLineFitConfig(start_offsets_m=((0.0, 0.0), (4.0, 0.0), (-4.0, 0.0)))
        start = _shifted(IMAGE_TO_COURT, 4.0, 0.0)
        fit = fit_to_lines_multistart(start, maps, cfg)
        assert fit is not None
        assert _error_m(fit.homography) < 0.1

    def test_keeps_the_best_score(self, maps: LineMaps) -> None:
        cfg = CourtLineFitConfig(start_offsets_m=((0.0, 0.0), (6.0, 6.0)))
        single = fit_to_lines(IMAGE_TO_COURT, maps, cfg)
        multi = fit_to_lines_multistart(IMAGE_TO_COURT, maps, cfg)
        assert single is not None and multi is not None
        assert multi.score >= single.score

    def test_none_when_no_start_fits(self, maps: LineMaps) -> None:
        away = _shifted(IMAGE_TO_COURT, 200.0, 200.0)
        assert fit_to_lines_multistart(away, maps, CourtLineFitConfig()) is None
