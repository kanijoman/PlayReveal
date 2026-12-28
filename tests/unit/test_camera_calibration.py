"""One calibration per match (#187): from the keyframes to where the court is in any other frame."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from playreveal.camera.calibration import (
    CourtNotFoundError,
    MatchCamera,
    calibrate_camera,
    calibrate_match,
)
from playreveal.camera.model import CameraViews
from playreveal.config import CameraConfig, CourtTrackingConfig
from playreveal.court.matching import FrameFeatures
from tests.unit.camera_scene import (
    POSITION,
    SCORE_BAR,
    SIZE,
    court_error_m,
    features_of,
    line_labels,
    look_at,
    panning_camera,
    pictures_of,
    scenery,
)

_CFG = CameraConfig(search_cameras=10_000)
_TRACK = CourtTrackingConfig()
_HALL = scenery(1)


@pytest.fixture(scope="module")
def match() -> tuple[CameraViews, MatchCamera]:
    """The true camera over a whole play and what the calibration makes of one frame in three."""
    truth = panning_camera(49, lens=0.12)
    keyframes = truth.take(np.arange(0, 49, 3))
    return truth, calibrate_camera(features_of(keyframes, _HALL), line_labels(keyframes), SIZE, None, _CFG, _TRACK)


def _match_with_close_ups() -> tuple[CameraViews, list[int], CameraViews]:
    """A match with five close-ups of a basket, their numbers, and the camera that would see the lines the model says:
    in the close-ups, those of another sport, a little to one side."""
    play = panning_camera(20, lens=0.1)
    aims = [(3.0 + 0.4 * i, 7.0 + 0.3 * i, 0.8) for i in range(5)]
    rotations = [look_at(POSITION, aim) for aim in aims]
    aside = [look_at(POSITION, (x + 2.0, y - 1.0, z)) for x, y, z in aims]
    focals = np.append(play.focals, np.full(5, 640 * 3.0))
    truth, shown = (replace(play, rotations=np.concatenate([play.rotations, turned]), focals=focals) for turned in (rotations, aside))
    return truth, list(range(20, 25)), shown


class TestCalibrateCamera:
    def test_it_finds_where_the_camera_stands_and_its_lens(self, match: tuple[CameraViews, MatchCamera]) -> None:
        """Held back too much, a lens like those of two halls of the bench left the court 0.4 m off (#188)."""
        truth, camera = match
        assert camera.views.position == pytest.approx(truth.position, abs=0.15) and camera.score > 0.95
        assert camera.views.lens == pytest.approx(0.12, abs=0.02)

    def test_the_court_is_in_its_place_in_every_keyframe(self, match: tuple[CameraViews, MatchCamera]) -> None:
        truth, camera = match
        members = truth.take([3 * i for i in camera.members])
        assert len(members) == 17 and court_error_m(camera.views, members) < 0.06

    def test_a_line_out_of_its_place_does_not_pass_for_a_lens(self) -> None:
        """The lens took in what the sideline was off, moved the camera 70 cm and the whole court with it."""
        truth = panning_camera(17, position=(13.9, -7.2, 4.9))
        labels = line_labels(truth, near_sideline_m=0.3)
        camera = calibrate_camera(features_of(truth, _HALL, seed=1), labels, SIZE, None, _CFG, _TRACK)
        assert camera.views.lens == pytest.approx(0.0, abs=0.01)
        assert court_error_m(camera.views, truth.take(camera.members)) < 0.04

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

    def test_a_camera_at_the_edge_of_the_floor_is_believed_regression(self) -> None:
        """Behind the scorers' table, on a tripod and nothing else: the court was in its place, and thrown away (#213)."""
        truth = panning_camera(17, position=(14.0, -7.3, 2.0))
        camera = calibrate_camera(features_of(truth, _HALL), line_labels(truth), SIZE, None, _CFG, _TRACK)
        assert camera.views.position == pytest.approx(truth.position, abs=0.15)
        assert court_error_m(camera.views, truth.take(camera.members)) < 0.06

    def test_close_ups_stay_where_their_links_put_them_regression(self) -> None:
        """The few lines they see dragged them metres away, links and all, and the rest of the match hid it (#214)."""
        truth, close, shown = _match_with_close_ups()
        camera = calibrate_camera(features_of(truth, _HALL), line_labels(shown), SIZE, None, _CFG, _TRACK)
        rows = [camera.members.index(i) for i in close]
        assert court_error_m(camera.views.take(rows), truth.take(close)) < 0.15
        assert court_error_m(camera.views, truth.take(camera.members)) < 0.1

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
        assert court_error_m(camera.views, truth.take(camera.members)) < 0.06
        placed = camera.locate(camera.see(pictures_of(truth.take([5]), 1)[0]))
        assert placed is not None and court_error_m(placed, truth.take([5])) < 0.08

    def test_without_keyframes_there_is_no_court(self) -> None:
        with pytest.raises(CourtNotFoundError):
            calibrate_match([], [], _CFG, _TRACK)


class TestLocate:
    def test_frames_that_took_no_part_get_the_court_too(self, match: tuple[CameraViews, MatchCamera]) -> None:
        truth, camera = match
        others = truth.take([i for i in range(49) if i % 3])
        placed = [camera.locate(f) for f in features_of(others, _HALL, seed=5)]
        assert all(p is not None for p in placed)
        errors = [court_error_m(p, others.take([i])) for i, p in enumerate(placed) if p is not None]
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
