"""From the video of a match to its camera (#187)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from playreveal.camera.model import project
from playreveal.camera.video import calibrate_video, keyframe_numbers
from playreveal.config import CameraConfig, Phase1Config
from playreveal.ingestion.video_reader import VideoReader
from tests.unit.camera_scene import line_labels, panning_camera, pictures_of

_CFG = CameraConfig()


class TestKeyframeNumbers:
    @pytest.mark.parametrize(("seconds", "fps", "count"), [
        (60, 25.0, 30), (60, 50.0, 30), (3, 30.0, 2), (7200, 25.0, 150),
        (2, 25.0, 2), (0.08, 25.0, 2), (0.04, 25.0, 1),  # one is not enough to calibrate, if there are two
    ])
    def test_one_every_two_seconds_from_two_to_the_maximum(self, seconds: float, fps: float, count: int) -> None:
        total = round(seconds * fps)
        numbers = keyframe_numbers(total, fps, _CFG)
        assert len(numbers) == count and 0 <= numbers[0] and numbers[-1] < total
        assert len(numbers) < 2 or np.ptp(np.diff(numbers)) <= 1  # evenly spread

    def test_no_frames_no_keyframes(self) -> None:
        assert keyframe_numbers(0, 25.0, _CFG) == []


class FakeLines:
    """The line model: it is asked for the keyframes in order."""

    def __init__(self, labels: list[np.ndarray]) -> None:
        self._labels = iter(labels)

    def labels(self, bgr: np.ndarray) -> np.ndarray:
        assert bgr.ndim == 3  # the whole picture in colour, not the grey one of the analysis
        return next(self._labels)


class TestCalibrateVideo:
    def test_the_camera_of_a_play_from_its_video(self, tmp_path: Path) -> None:
        """Four seconds from one basket to the other, twice as large as the pictures that are analysed."""
        truth = panning_camera(200).take(range(100))
        path = tmp_path / "play.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (1280, 720))
        for grey in pictures_of(truth, 1):
            writer.write(cv2.cvtColor(cv2.resize(grey, (1280, 720)), cv2.COLOR_GRAY2BGR))
        writer.release()
        cfg = Phase1Config(camera=CameraConfig(keyframe_every_s=0.32, search_cameras=10_000))
        numbers, done = keyframe_numbers(100, 25.0, cfg.camera), []
        camera = calibrate_video(VideoReader(path), FakeLines(line_labels(truth.take(numbers))), cfg,
                                 progress_cb=lambda at, total: done.append((at, total)))
        assert camera.views.size == (640, 360) and camera.views.position == pytest.approx(truth.position, abs=0.3)
        assert done == [(i + 1, len(numbers)) for i in range(len(numbers))]
        point = np.array([[14.0, 7.5, 0.0]])
        real = project(truth.take([numbers[i] for i in camera.members]), point)[0]
        assert np.linalg.norm(project(camera.views, point)[0] - real, axis=-1).max() < 2.0
