"""The camera of a match from points of the court marked by a person in a few keyframes (#188)."""

from __future__ import annotations

import numpy as np
import pytest

from playreveal.camera.calibration import CourtNotFoundError, links_between
from playreveal.camera.keyframe_map import KeyframeMap, Motions, map_keyframes
from playreveal.camera.marked import (
    FrameMarks,
    MarkedPoints,
    calibrate_marked,
    camera_from_marks,
    pack_marks,
)
from playreveal.camera.model import CameraViews, project
from playreveal.config import CameraConfig, CourtTrackingConfig
from playreveal.court.landmarks import COURT_LANDMARKS
from tests.unit.camera_scene import (
    SCORE_BAR,
    SIZE,
    court_error_m,
    features_of,
    panning_camera,
    pictures_of,
    scenery,
)

_CFG, _TRACK = CameraConfig(), CourtTrackingConfig()
_COUNT = 16


def _marks(truth: CameraViews, row: int, count: int, *, noise_px: float = 0.7) -> FrameMarks:
    """The *count* landmarks nearest to the middle of the picture, as a person would mark them."""
    court = np.array([[mark.x_m, mark.y_m] for mark in COURT_LANDMARKS])
    pixels = project(truth.take([row]), np.column_stack([court, np.zeros(len(court))]))[0][0]
    chosen = np.linalg.norm(pixels - np.array(SIZE) / 2, axis=1).argsort()[:count]
    return FrameMarks(court[chosen], pixels[chosen] + np.random.default_rng(row).normal(0, noise_px, (count, 2)))


def _mapped(truth: CameraViews) -> tuple[KeyframeMap, Motions]:
    motions = links_between(features_of(truth, scenery(1)), _TRACK)
    return map_keyframes(motions, len(truth), SIZE, _CFG), motions


@pytest.fixture(scope="module")
def seen() -> tuple[CameraViews, KeyframeMap, Motions]:
    truth = panning_camera(_COUNT, lens=0.1)
    return truth, *_mapped(truth)


class TestMarkedPoints:
    @pytest.mark.parametrize("lens", [0.0, 0.1])
    def test_their_slope_is_the_measured_one(self, lens: float) -> None:
        truth = panning_camera(3, lens=lens)
        evidence = MarkedPoints(*pack_marks({0: _marks(truth, 0, 6), 2: _marks(truth, 2, 4)}), 2.0)
        unknowns, size = 4 * 3 + 4, 1e-6
        views = truth.moved(np.random.default_rng(0).normal(0, 0.004, unknowns))
        equations = evidence.equations(views)
        slope = np.bincount(equations.unknowns.ravel(), equations.slope.ravel(), unknowns)
        measured = [(evidence.cost(views.moved(e)) - evidence.cost(views.moved(-e))) / (2 * size) for e in np.eye(unknowns) * size]
        assert 2 * slope == pytest.approx(np.array(measured), rel=1e-3, abs=1e-3)
        assert not slope[4:8].any() and slope[:4].all()  # nobody marked anything in the second view


class TestCameraFromMarks:
    def test_a_few_points_in_two_keyframes_place_the_court_in_all(self, seen: tuple[CameraViews, KeyframeMap, Motions]) -> None:
        truth, found, motions = seen
        camera = camera_from_marks(found, motions, {0: _marks(truth, 0, 6), 8: _marks(truth, 8, 6)}, _CFG, _TRACK)
        assert len(found.members) == _COUNT and court_error_m(camera, truth.take(found.members)) < 0.08
        assert camera.position == pytest.approx(truth.position, abs=0.4) and camera.lens == pytest.approx(0.1, abs=0.04)

    def test_a_point_marked_as_another_does_not_drag_the_court(self, seen: tuple[CameraViews, KeyframeMap, Motions]) -> None:
        truth, found, motions = seen
        first, second = _marks(truth, 0, 7), _marks(truth, 8, 7)
        first.court[2] += (0.0, 3.0)
        camera = camera_from_marks(found, motions, {0: first, 8: second}, _CFG, _TRACK)
        assert court_error_m(camera, truth.take(found.members)) < 0.1

    @pytest.mark.parametrize("name", ["too few", "three of four in a line", "of a keyframe that is not in the map", "none"])
    def test_it_says_when_the_marks_are_not_enough(self, seen: tuple[CameraViews, KeyframeMap, Motions], name: str) -> None:
        truth, found, motions = seen
        line = np.array([[14.0, 1.0], [14.0, 7.5], [14.0, 14.0], [10.0, 7.5]])
        pixels = project(truth.take([4]), np.column_stack([line, np.zeros(4)]))[0][0]
        marks = {"too few": {0: _marks(truth, 0, 3), 8: _marks(truth, 8, 3)}, "three of four in a line": {4: FrameMarks(line, pixels)},
                 "of a keyframe that is not in the map": {99: _marks(truth, 0, 6)}, "none": {}}[name]
        with pytest.raises(CourtNotFoundError, match="puntos"):
            camera_from_marks(found, motions, marks, _CFG, _TRACK)

    def test_a_camera_where_none_can_be_is_not_believed(self, seen: tuple[CameraViews, KeyframeMap, Motions]) -> None:
        truth, found, motions = seen
        strict = _CFG.model_copy(update={"camera_ranges_m": ((3.0, 25.0), (-28.0, -12.0), (2.5, 14.0))})
        with pytest.raises(CourtNotFoundError, match="donde no puede haber ninguna"):
            camera_from_marks(found, motions, {0: _marks(truth, 0, 6), 8: _marks(truth, 8, 6)}, strict, _TRACK)


class TestCalibrateMarked:
    def test_from_the_pictures_and_a_few_points_to_a_camera_that_places_any_frame(self) -> None:
        """What a hall whose lines the model does not see gets: the same camera as the others."""
        truth = panning_camera(17)
        camera = calibrate_marked(pictures_of(truth, 1, graphics=True), {0: _marks(truth, 0, 6), 8: _marks(truth, 8, 6)}, _CFG, _TRACK)
        assert court_error_m(camera.views, truth.take(camera.members)) < 0.1 and camera.score == 1.0
        assert camera.hidden is not None and camera.hidden[SCORE_BAR].all()
        placed = camera.locate(camera.see(pictures_of(truth.take([5]), 1)[0]))
        assert placed is not None and court_error_m(placed, truth.take([5])) < 0.12

    def test_its_score_says_how_many_marks_are_in_place(self) -> None:
        truth = panning_camera(17)
        first, second = _marks(truth, 0, 7), _marks(truth, 8, 7)
        first.court[2] += (0.0, 3.0)
        camera = calibrate_marked(pictures_of(truth, 1), {0: first, 8: second}, _CFG, _TRACK)
        assert camera.score == pytest.approx(13 / 14)

    def test_without_keyframes_there_is_no_court(self) -> None:
        with pytest.raises(CourtNotFoundError):
            calibrate_marked([], {}, _CFG, _TRACK)
