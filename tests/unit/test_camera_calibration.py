"""One calibration per match (#187): from the keyframes to where the court is in any other frame."""

from __future__ import annotations

import numpy as np
import pytest

from playreveal.camera.calibration import (
    CourtNotFoundError,
    MatchCamera,
    calibrate_camera,
    calibrate_match,
)
from playreveal.camera.model import CameraViews, image_to_court, project
from playreveal.config import CameraConfig, CourtTrackingConfig
from playreveal.court.matching import FrameFeatures
from tests.unit.camera_scene import (
    SCORE_BAR,
    SIZE,
    features_of,
    line_labels,
    panning_camera,
    pictures_of,
    scenery,
)

_CFG = CameraConfig(search_cameras=10_000)
_TRACK = CourtTrackingConfig()
_HALL = scenery(1)


def _court_error_m(found: CameraViews, truth: CameraViews) -> float:
    """Mean distance between where the court is in the pictures and where *found* puts it."""
    court = np.stack(np.meshgrid(np.arange(0, 28.1), np.arange(0, 15.1)), -1).reshape(-1, 2)
    pixels, in_front = project(truth, np.column_stack([court, np.zeros(len(court))]))
    errors = []
    for matrix, px, front in zip(image_to_court(found), pixels, in_front, strict=True):
        seen = front & (px >= 0).all(axis=1) & (px <= SIZE).all(axis=1)
        back = np.column_stack([px[seen], np.ones(seen.sum())]) @ matrix.T
        errors.append(np.linalg.norm(back[:, :2] / back[:, 2:] - court[seen], axis=1))
    return float(np.concatenate(errors).mean())


@pytest.fixture(scope="module")
def match() -> tuple[CameraViews, MatchCamera]:
    """The true camera over a whole play and what the calibration makes of one frame in three."""
    truth = panning_camera(49, lens=0.06)
    keyframes = truth.take(np.arange(0, 49, 3))
    return truth, calibrate_camera(features_of(keyframes, _HALL), line_labels(keyframes), SIZE, None, _CFG, _TRACK)


class TestCalibrateCamera:
    def test_it_finds_where_the_camera_stands(self, match: tuple[CameraViews, MatchCamera]) -> None:
        """And part of its lens: it is held back towards none (`usual_lens`), which hardly moves the court."""
        truth, camera = match
        assert camera.views.position == pytest.approx(truth.position, abs=0.15) and camera.score > 0.95
        assert 0.02 < camera.views.lens < 0.07

    def test_the_court_is_in_its_place_in_every_keyframe(self, match: tuple[CameraViews, MatchCamera]) -> None:
        truth, camera = match
        members = truth.take([3 * i for i in camera.members])
        assert len(members) == 17 and _court_error_m(camera.views, members) < 0.06

    def test_a_line_out_of_its_place_does_not_pass_for_a_lens(self) -> None:
        """The lens took in what the sideline was off, moved the camera 70 cm and the whole court with it."""
        truth = panning_camera(17, position=(13.9, -7.2, 4.9))
        labels = line_labels(truth, near_sideline_m=0.3)
        camera = calibrate_camera(features_of(truth, _HALL, seed=1), labels, SIZE, None, _CFG, _TRACK)
        assert camera.views.lens == pytest.approx(0.0, abs=0.01)
        assert _court_error_m(camera.views, truth.take(camera.members)) < 0.04

    @pytest.mark.parametrize("name", ["no lines", "lines of somewhere else", "nothing in common", "no frames"])
    def test_it_says_that_there_is_no_court_instead_of_inventing_one(self, name: str) -> None:
        truth = panning_camera(12)
        found, labels = features_of(truth, _HALL), line_labels(truth)
        if name == "no lines":
            labels = [np.zeros_like(image) for image in labels]
        elif name == "lines of somewhere else":
            labels = [np.roll(image[::-1], 97 * i, axis=1) for i, image in enumerate(labels)]
        elif name == "nothing in common":
            found = [features_of(truth.take([i]), scenery(50 + i))[0] for i in range(12)]
        else:
            found, labels = [], []
        with pytest.raises(CourtNotFoundError):
            calibrate_camera(found, labels, SIZE, None, _CFG, _TRACK)

    def test_a_camera_that_stands_where_none_can_is_not_believed(self) -> None:
        truth = panning_camera(12)
        strict = _CFG.model_copy(update={"camera_ranges_m": ((3.0, 25.0), (-28.0, -12.0), (2.5, 14.0))})
        with pytest.raises(CourtNotFoundError, match="donde no puede haber ninguna"):
            calibrate_camera(features_of(truth, _HALL), line_labels(truth), SIZE, None, strict, _TRACK)


class TestCalibrateMatch:
    def test_from_the_pictures_of_the_keyframes_to_the_camera(self) -> None:
        """With the score bar of the broadcast, which would tie every keyframe to the same view."""
        truth = panning_camera(17)
        camera = calibrate_match(pictures_of(truth, 1, graphics=True), line_labels(truth), _CFG, _TRACK)
        assert camera.hidden is not None and camera.hidden[SCORE_BAR].all() and camera.hidden.mean() < 0.1
        assert _court_error_m(camera.views, truth.take(camera.members)) < 0.06
        placed = camera.locate(camera.see(pictures_of(truth.take([5]), 1)[0]))
        assert placed is not None and _court_error_m(placed, truth.take([5])) < 0.08

    def test_without_keyframes_there_is_no_court(self) -> None:
        with pytest.raises(CourtNotFoundError):
            calibrate_match([], [], _CFG, _TRACK)


class TestLocate:
    def test_frames_that_took_no_part_get_the_court_too(self, match: tuple[CameraViews, MatchCamera]) -> None:
        truth, camera = match
        others = truth.take([i for i in range(49) if i % 3])
        placed = [camera.locate(f) for f in features_of(others, _HALL, seed=5)]
        assert all(p is not None for p in placed)
        errors = [_court_error_m(p, others.take([i])) for i, p in enumerate(placed) if p is not None]
        assert np.mean(errors) < 0.08 and max(errors) < 0.2

    def test_knowing_where_it_looked_before_gives_the_same_place(self, match: tuple[CameraViews, MatchCamera]) -> None:
        truth, camera = match
        frame = features_of(truth.take([20]), _HALL, seed=5)[0]
        alone, followed = camera.locate(frame), camera.locate(frame, near=camera.locate(features_of(truth.take([19]), _HALL)[0]))
        assert alone is not None and followed is not None
        assert followed.rotations == pytest.approx(alone.rotations, abs=2e-3)

    @pytest.mark.parametrize("name", ["another place", "blank"])
    def test_a_frame_that_does_not_show_the_hall_has_no_court(self, match: tuple[CameraViews, MatchCamera], name: str) -> None:
        truth, camera = match
        blank = FrameFeatures(np.empty((0, 2), np.float32), np.empty((0, 0), np.float32))
        frame = blank if name == "blank" else features_of(truth.take([10]), scenery(77))[0]
        assert camera.locate(frame) is None
