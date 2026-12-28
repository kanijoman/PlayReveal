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
from tests.unit.camera_scene import box_at, panning_camera, pictures_of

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


class TestCourt:
    """The court as the camera sees it in each frame, for whoever has boxes of the video (#20)."""

    _PATH = CameraPath(np.array([3, 4, 5, 9]), _PLAY.take([30, 40, 180, 190]), cuts=(5, 7))

    @pytest.mark.parametrize("frame_size", [(640, 360), (1920, 1080)])
    def test_everyone_is_where_they_stand_whatever_the_size_of_the_video(self, frame_size: tuple[int, int]) -> None:
        there = [(12.0, 6.0), (15.5, 14.0)]
        looks = {3: 30, 4: 40, 5: 180, 9: 190}
        feet = [box_at(_PLAY.take([row]), *place, frame_size).foot_point() for row in looks.values() for place in there]
        places = self._PATH.court(frame_size).places(np.repeat(list(looks), 2), np.array(feet))
        assert places == pytest.approx(np.array(there * 4), abs=1e-3)

    def test_frames_without_a_camera_have_no_court_and_nobody_is_followed_across_them(self) -> None:
        court = self._PATH.court((640, 360))
        assert court.frames.tolist() == [3, 4, 5, 9]
        assert court.stretches == [range(3, 5), range(5, 6), range(9, 10)]

    def test_someone_above_the_horizon_stands_nowhere(self) -> None:
        x, y = box_at(_PLAY.take([30]), 12.0, 6.0, (640, 360)).foot_point()
        places = self._PATH.court((640, 360)).places(np.array([3, 3]), np.array([[x, -800.0], [x, y]]))
        assert np.isnan(places[0]).all() and places[1] == pytest.approx([12.0, 6.0], abs=1e-3)


class TestFollow:
    def test_every_frame_of_a_shot_has_its_camera_with_one_in_five_placed(
        self, camera: MatchCamera, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        play = _PLAY.take(np.arange(40, 105))  # where it turns the fastest, some 20 degrees a second
        grays = pictures_of(play, _HALL)
        path = follow(camera, grays, _FPS)
        assert path.frames.tolist() == list(range(65)) and path.cuts == ()
        assert _off_px(path, play).mean() < 1.0 and _off_px(path, play).max() < 2.5
        assert _placed_frames(camera, grays, monkeypatch) == 14  # 0, 5, … 60 and the last one

    def test_a_camera_that_stops_dead_is_followed_regression(self, camera: MatchCamera) -> None:
        """mollet-sese-1 (#193): it stops in four frames, and with one placed every 0.4 s it was 28 cm off meanwhile."""
        speeds = [4] * 16 + [3, 2, 1] + [0] * 21  # quarters of what it turns in a frame of the match
        play = panning_camera(1000).take(160 + np.cumsum([0, *speeds]))
        path = follow(camera, pictures_of(play, _HALL), _FPS)
        assert path.frames.tolist() == list(range(41)) and _off_px(path, play).mean() < 0.8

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

    def test_the_camera_does_not_travel_across_a_wipe_regression(self, camera: MatchCamera) -> None:
        """adareva-sevilla-1 (review of #192): a graphic covers the picture between live play and a replay, too
        gradually to be a cut, and the camera was made to turn up to 18 degrees behind it."""
        grays = pictures_of(_PLAY.take([*range(40, 60), *range(75, 96)]), _HALL)
        graphic = pictures_of(_PLAY.take([0]), _ELSEWHERE)[0]
        for i in range(12, 29):  # it comes in five frames, stays for eight and goes in another five
            shows = min(i - 11, 29 - i, 5) / 5
            grays[i] = np.round((1 - shows) * grays[i] + shows * graphic).astype(np.uint8)
        path = follow(camera, grays, _FPS)
        assert path.cuts == () and path.frames.tolist() == [*range(11), *range(30, 41)]  # not placed: 15, 20 and 25

    @pytest.mark.parametrize("count", [0, 1, 2])
    def test_a_video_of_hardly_any_frames(self, camera: MatchCamera, count: int) -> None:
        path = follow(camera, pictures_of(_PLAY.take(range(count)), _HALL), _FPS)
        assert path.frames.tolist() == list(range(count)) and len(path.views) == count

    @pytest.mark.parametrize(("fps", "placed"), [(50.0, 5), (24.9989, 9)])  # one in ten; one in five, not in four
    def test_the_samples_are_as_far_apart_in_time_at_any_frame_rate(
        self, camera: MatchCamera, monkeypatch: pytest.MonkeyPatch, fps: float, placed: int
    ) -> None:
        grays = pictures_of(_PLAY.take([0] * 41), _HALL)
        monkeypatch.setattr("tests.unit.test_camera_path._FPS", fps)
        assert _placed_frames(camera, grays, monkeypatch) == placed
