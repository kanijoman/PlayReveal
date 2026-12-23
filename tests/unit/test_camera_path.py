"""Where the camera looks in every frame of a video (#187): placed in a few of them, followed in the rest."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest

from playreveal.camera.calibration import MatchCamera
from playreveal.camera.model import CameraViews, project
from playreveal.camera.path import CameraPath, follow
from playreveal.config import CameraConfig, CourtTrackingConfig
from playreveal.court.matching import extract_features
from tests.unit.camera_scene import panning_camera, pictures_of

_HALL, _ELSEWHERE = 1, 2
_FPS = 25.0
_CFG = CameraConfig()
_TRACK = CourtTrackingConfig()
_PLAY = panning_camera(250)  # ten seconds: from one basket to the other and back


@pytest.fixture(scope="module")
def camera() -> MatchCamera:
    """The camera of the match, already calibrated: a keyframe a second."""
    keyframes = _PLAY.take(np.arange(0, 250, 25))
    features = [extract_features(grey, _TRACK, None) for grey in pictures_of(keyframes, _HALL)]
    return MatchCamera(list(range(10)), features, keyframes, 1.0, None, _CFG, _TRACK)


def _off_px(path: CameraPath, truth: CameraViews) -> np.ndarray:
    """Per frame of the path, how far it sees the middle of the court and four points around from where they are."""
    points = np.array([[14.0, 7.5, 0.0], [10, 5, 0], [18, 5, 0], [10, 10, 0], [18, 10, 0]])
    found, real = project(path.views, points)[0], project(truth.take(path.frames), points)[0]
    return np.linalg.norm(found - real, axis=-1).mean(axis=1)


def _placed_frames(camera: MatchCamera, grays: Sequence[np.ndarray], monkeypatch: pytest.MonkeyPatch) -> int:
    calls: list[int] = []
    locate = MatchCamera.locate

    def counted(self: MatchCamera, *args: object, **kwargs: object) -> CameraViews | None:
        calls.append(1)
        return locate(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(MatchCamera, "locate", counted)
    follow(camera, grays, _FPS)
    return len(calls)


class TestFollow:
    def test_every_frame_of_a_shot_has_its_camera_with_one_in_ten_placed(
        self, camera: MatchCamera, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        play = _PLAY.take(np.arange(40, 105))  # where it turns the fastest, some 20 degrees a second
        grays = pictures_of(play, _HALL)
        path = follow(camera, grays, _FPS)
        assert path.frames.tolist() == list(range(65)) and path.cuts == ()
        assert _off_px(path, play).mean() < 1.0 and _off_px(path, play).max() < 2.5
        assert _placed_frames(camera, grays, monkeypatch) == 8  # 0, 10, … 60 and the last one

    def test_the_camera_does_not_travel_across_a_cut(self, camera: MatchCamera) -> None:
        """From one basket to the other in one frame: halfway there would be the middle of the court."""
        shots = _PLAY.take([*range(0, 25), *range(115, 128)])
        path = follow(camera, pictures_of(shots, _HALL), _FPS)
        assert path.cuts == (25,) and path.frames.tolist() == list(range(38))
        assert _off_px(path, shots).max() < 2.5

    def test_frames_of_somewhere_else_have_no_camera(self, camera: MatchCamera) -> None:
        play = _PLAY.take(np.arange(100, 125))
        path = follow(camera, [*pictures_of(play, _HALL), *pictures_of(_PLAY.take(range(20)), _ELSEWHERE)], _FPS)
        assert path.cuts == (25,) and path.frames.tolist() == list(range(25))

    def test_between_samples_too_far_apart_nothing_is_supposed(self, camera: MatchCamera) -> None:
        strict = MatchCamera(camera.members, camera.features, camera.views, 1.0, None,
                             _CFG.model_copy(update={"sample_max_gap_s": 0.3}), _TRACK)
        path = follow(strict, pictures_of(_PLAY.take(range(24)), _HALL), _FPS)
        assert path.frames.tolist() == [0, 10, *range(20, 24)]  # the last two samples are close enough

    @pytest.mark.parametrize("count", [0, 1, 2])
    def test_a_video_of_hardly_any_frames(self, camera: MatchCamera, count: int) -> None:
        path = follow(camera, pictures_of(_PLAY.take(range(count)), _HALL), _FPS)
        assert path.frames.tolist() == list(range(count)) and len(path.views) == count

    def test_the_samples_are_as_far_apart_in_time_at_any_frame_rate(
        self, camera: MatchCamera, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        grays = pictures_of(_PLAY.take([0] * 41), _HALL)
        monkeypatch.setattr("tests.unit.test_camera_path._FPS", 50.0)
        assert _placed_frames(camera, grays, monkeypatch) == 3  # 0, 20 and 40
