"""The camera of a match is only looked for once (#17): the next analysis of its video finds the one that this one found."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from playreveal.camera.calibration import CourtNotFoundError, MatchCamera
from playreveal.config import CameraConfig, CourtTrackingConfig, Phase1Config
from playreveal.court.matching import extract_features
from playreveal.court.models import CourtSize
from playreveal.pipeline import match_camera as module
from playreveal.pipeline.match_camera import match_camera
from tests.unit.camera_scene import panning_camera, pictures_of

pytestmark = pytest.mark.unit

_VIDEO, _LOOKS = SimpleNamespace(), panning_camera(250)


def _camera(hidden: np.ndarray | None) -> MatchCamera:
    """One of ten keyframes, of which the calibration took all but the third."""
    members = [0, 1, 3, 4, 5, 6, 7, 8, 9]
    keyframes = replace(_LOOKS.take(np.arange(0, 250, 25)[members]), court=CourtSize(27.2, 14.6))
    features = [extract_features(grey, CourtTrackingConfig(), hidden) for grey in pictures_of(keyframes, 1)]
    return MatchCamera(members, features, keyframes, 0.93, hidden, CameraConfig(), CourtTrackingConfig())


@pytest.fixture()
def outcomes(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """What each search of the camera ends with: there is none if there is nothing left."""
    left: list[object] = []

    def calibrate(*_: object) -> object:
        outcome = left.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(module, "calibrate_video", calibrate)
    return left


@pytest.mark.parametrize("graphics", [False, True])
def test_the_one_that_was_found_places_the_frames_in_the_same_way(tmp_path: Path, outcomes: list[object], graphics: bool) -> None:
    hidden = np.zeros((360, 640), bool)
    hidden[320:350, 240:400] = True
    outcomes.append(_camera(hidden if graphics else None))
    first, again = (match_camera(_VIDEO, Phase1Config(), tmp_path) for _ in range(2))
    assert outcomes == [] and again.members == first.members == [0, 1, 3, 4, 5, 6, 7, 8, 9] and again.score == first.score == 0.93
    (grey,) = pictures_of(_LOOKS.take([37]), 1)
    one, other = (camera.locate(camera.see(grey)) for camera in (first, again))
    assert one is not None and other is not None and other.size == one.size == (640, 360) and other.lens == one.lens
    assert other.court == one.court == (27.2, 14.6)
    assert all(np.array_equal(getattr(one, name), getattr(other, name)) for name in ("rotations", "focals", "position"))
    assert np.array_equal(first.see(grey).points, again.see(grey).points)
    assert np.allclose(one.focals, _LOOKS.focals[37], rtol=0.01)


def test_a_court_that_was_not_found_is_not_looked_for_again(tmp_path: Path, outcomes: list[object]) -> None:
    """It takes as long as finding it, and whoever then marks it by hand would have to wait again."""
    outcomes.append(CourtNotFoundError("no se ve ninguna línea de la pista"))
    for _ in range(2):
        with pytest.raises(CourtNotFoundError, match="ninguna línea de la pista"):
            match_camera(_VIDEO, Phase1Config(), tmp_path)


@pytest.mark.parametrize("failure", [FileNotFoundError("Weights not found: court_lines.pt"), RuntimeError("CUDA error: out of memory")])
def test_a_search_that_could_not_be_made_says_nothing_of_the_court(tmp_path: Path, outcomes: list[object], failure: Exception) -> None:
    outcomes += [failure, _camera(None)]
    with pytest.raises(type(failure), match=str(failure)):
        match_camera(_VIDEO, Phase1Config(), tmp_path)
    assert match_camera(_VIDEO, Phase1Config(), tmp_path).score == 0.93
