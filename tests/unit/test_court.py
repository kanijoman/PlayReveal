"""Unit tests for CourtHomographyEstimator and CourtCoordinateTransformer."""

from __future__ import annotations

import numpy as np
import pytest

from playreveal.court.coordinates import CourtCoordinateTransformer
from playreveal.court.homography import (
    CourtHomographyEstimator,
    InsufficientControlPointsError,
    has_well_spread_quad,
)
from playreveal.court.models import ControlPoint, CourtPoint, HomographyMatrix

pytestmark = pytest.mark.unit


class TestCourtHomographyEstimator:
    def test_estimate_returns_matrix(self, reference_control_points) -> None:
        estimator = CourtHomographyEstimator(reference_control_points)
        h = estimator.estimate()
        assert isinstance(h, HomographyMatrix)
        assert h.matrix.shape == (3, 3)

    def test_raises_with_fewer_than_4_points(self) -> None:
        points = [
            ControlPoint(
                pixel_x=0,
                pixel_y=0,
                court=CourtPoint(x_m=0.0, y_m=0.0),
            )
        ] * 3
        estimator = CourtHomographyEstimator(points)
        with pytest.raises(InsufficientControlPointsError):
            estimator.estimate()

    def test_homography_round_trip_accuracy(self, reference_control_points) -> None:
        """Applying the homography to pixel coords should recover court coords."""
        estimator = CourtHomographyEstimator(reference_control_points)
        h = estimator.estimate()

        # Test a known point from our control set
        pt = reference_control_points[0]
        court = h.apply((pt.pixel_x, pt.pixel_y))

        assert court.x_m == pytest.approx(pt.court.x_m, abs=0.5)
        assert court.y_m == pytest.approx(pt.court.y_m, abs=0.5)


class TestInsideTheCourt:
    @pytest.mark.parametrize(("x", "y", "margin", "inside"), [
        (0.0, 0.0, 0.0, True), (28.0, 15.0, 0.0, True), (14.0, 7.5, 0.0, True),  # the lines are part of the court
        (-0.01, 7.0, 0.0, False), (28.01, 7.0, 0.0, False), (14.0, -0.01, 0.0, False), (14.0, 15.01, 0.0, False),
        (-2.0, 17.0, 2.0, True), (30.1, 7.0, 2.0, False),  # two metres around it
    ])
    def test_a_point_is_inside_up_to_the_lines_or_a_margin_around_them(
        self, x: float, y: float, margin: float, inside: bool
    ) -> None:
        assert CourtPoint(x_m=x, y_m=y).is_in_court(margin) is inside


class TestWellSpread:
    def test_repeated_points_on_a_line_are_not_spread(self) -> None:
        line = np.array([[0.0, y] for y in (0.0, 0.9, 5.05, 9.95)] * 50)
        assert not has_well_spread_quad(line, 1.0)

    def test_a_quad_among_many_repeats(self) -> None:
        court = np.array([[0.0, 0.0], [14.0, 0.0], [14.0, 15.0], [0.0, 15.0]] * 100)
        assert has_well_spread_quad(court, 1.0)


class TestHomographyMatrixSerialization:
    def test_to_dict_from_dict_round_trip(self, reference_homography) -> None:
        d = reference_homography.to_dict()
        restored = HomographyMatrix.from_dict(d)
        np.testing.assert_allclose(restored.matrix, reference_homography.matrix, rtol=1e-5)

    def test_apply_batch_consistent_with_apply(self, reference_homography) -> None:
        pts = [(100, 200), (500, 300)]
        single = [reference_homography.apply(p) for p in pts]
        batch = reference_homography.apply_batch(pts)
        for s, b in zip(single, batch):
            assert s.x_m == pytest.approx(b.x_m, abs=1e-4)
            assert s.y_m == pytest.approx(b.y_m, abs=1e-4)


class TestCourtCoordinateTransformer:
    def test_transforms_pixel_to_court(self, reference_homography) -> None:
        transformer = CourtCoordinateTransformer(homography=reference_homography)
        court = transformer.pixel_to_court(100, 100)
        # corner point should be near (0, 0)
        assert court.x_m == pytest.approx(0.0, abs=1.0)
        assert court.y_m == pytest.approx(0.0, abs=1.0)

    def test_transforms_track_snapshot(self, sample_track_frame, reference_homography) -> None:
        transformer = CourtCoordinateTransformer(homography=reference_homography)
        snapshot = sample_track_frame.snapshots[0]
        court = transformer.track_to_court(snapshot)
        assert isinstance(court.x_m, float)
        assert isinstance(court.y_m, float)
