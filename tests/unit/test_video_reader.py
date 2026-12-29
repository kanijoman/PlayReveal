"""Unit tests for VideoReader frame iteration and resampling."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from playreveal.ingestion.video_reader import VideoReader

pytestmark = pytest.mark.unit


def _make_mock_cap(n_frames: int = 30, source_fps: float = 30.0) -> MagicMock:
    """Return a cv2.VideoCapture mock that yields n_frames of green frames."""
    cap = MagicMock()
    cap.isOpened.return_value = True

    import cv2 as _cv2
    cap.get.side_effect = lambda prop: {
        _cv2.CAP_PROP_FPS: source_fps,
        _cv2.CAP_PROP_FRAME_WIDTH: 1280.0,
        _cv2.CAP_PROP_FRAME_HEIGHT: 720.0,
        _cv2.CAP_PROP_FRAME_COUNT: float(n_frames),
        _cv2.CAP_PROP_POS_MSEC: 0.0,
    }.get(int(prop), 0.0)

    frame_bgr = np.zeros((720, 1280, 3), dtype=np.uint8)
    cap.grab.side_effect = [True] * n_frames + [False]
    cap.retrieve.return_value = (True, frame_bgr)
    return cap


class TestVideoReader:
    def test_yields_frames_at_target_fps(self, tmp_path: Path) -> None:
        """At 30 source fps → 5 target fps: expect every 6th frame (10 total from 60)."""
        fake_video = tmp_path / "fake.mp4"
        fake_video.write_bytes(b"dummy")

        cap_mock = _make_mock_cap(n_frames=60, source_fps=30.0)

        with patch("cv2.VideoCapture", return_value=cap_mock):
            reader = VideoReader(path=fake_video, target_fps=5.0)
            frames = list(reader.frames())

        # 60 source frames at step=6 → 10 yielded frames
        assert len(frames) == 10

    def test_frame_has_correct_bgr_shape(self, tmp_path: Path) -> None:
        fake_video = tmp_path / "fake.mp4"
        fake_video.write_bytes(b"dummy")
        cap_mock = _make_mock_cap(n_frames=5, source_fps=25.0)

        with patch("cv2.VideoCapture", return_value=cap_mock):
            reader = VideoReader(path=fake_video, target_fps=25.0)
            frames = list(reader.frames())

        assert len(frames) > 0
        assert frames[0].bgr.shape == (720, 1280, 3)

    def test_frame_indices_are_monotonically_increasing(self, tmp_path: Path) -> None:
        fake_video = tmp_path / "fake.mp4"
        fake_video.write_bytes(b"dummy")
        cap_mock = _make_mock_cap(n_frames=30, source_fps=25.0)

        with patch("cv2.VideoCapture", return_value=cap_mock):
            reader = VideoReader(path=fake_video, target_fps=25.0)
            frames = list(reader.frames())

        indices = [f.index for f in frames]
        assert indices == sorted(indices)
        assert len(set(indices)) == len(indices)

    def test_raises_when_file_not_found(self) -> None:
        from playreveal.ingestion.video_reader import VideoReadError
        with pytest.raises(VideoReadError):
            VideoReader(path=Path("nonexistent_file.mp4"), target_fps=25.0)


class TestPicturesAt:
    @pytest.fixture
    def video(self, tmp_path: Path) -> Path:
        """Forty frames, each of them as bright as five times its number."""
        path = tmp_path / "v.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (64, 48))
        for number in range(40):
            writer.write(np.full((48, 64, 3), 5 * number, np.uint8))
        writer.release()
        return path

    def test_it_jumps_to_the_frames_asked_for(self, video: Path) -> None:
        in_a_row = [frame.bgr for frame in VideoReader(video).frames()]
        for number, picture in VideoReader(video).pictures_at([3, 20, 39]):
            assert np.array_equal(picture, in_a_row[number])
        assert len({picture.mean() for picture in in_a_row}) == 40  # no two frames alike

    def test_frames_that_are_not_there_are_left_out(self, video: Path) -> None:
        assert [number for number, _ in VideoReader(video).pictures_at([400, 5])] == [5]

    def test_it_goes_by_the_others_when_many_are_asked_for(self, video: Path) -> None:
        in_a_row = [frame.bgr for frame in VideoReader(video).frames()]
        found = dict(VideoReader(video).pictures_along([39, 3, 20, 3, 400]))
        assert list(found) == [3, 20, 39] and all(np.array_equal(picture, in_a_row[n]) for n, picture in found.items())
        assert list(VideoReader(video).pictures_along([])) == []


class TestGoingOn:
    """An analysis that was interrupted goes on where it was (#17): with the same frames as if it had not stopped."""

    @pytest.fixture(scope="class")
    def video(self, tmp_path_factory: pytest.TempPathFactory) -> Path:
        """Sixteen seconds in which no two frames are alike."""
        path = tmp_path_factory.mktemp("video") / "v.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (64, 48))
        rng = np.random.default_rng(0)
        for _ in range(400):
            writer.write(rng.integers(0, 255, (48, 64, 3), np.uint8))
        writer.release()
        return path

    @pytest.mark.parametrize("target_fps", [25.0, 12.5])
    @pytest.mark.parametrize("read", [1, 30, 171, 200])
    def test_after_the_frames_already_read_come_the_same_ones(self, video: Path, target_fps: float, read: int) -> None:
        whole = list(VideoReader(video, target_fps).frames())
        rest = list(VideoReader(video, target_fps).frames(after=[frame.timestamp_ms for frame in whole[:read]]))
        assert rest == whole[read:]
        assert all(np.array_equal(one.bgr, other.bgr) for one, other in zip(rest, whole[read:], strict=True))

    def test_what_has_gone_by_is_not_read_again(self, video: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """An hour and a half of a match takes minutes."""
        whole, opened, caps = [frame.timestamp_ms for frame in VideoReader(video).frames()], cv2.VideoCapture, []

        def opening(path: str) -> MagicMock:
            caps.append(MagicMock(wraps=opened(path)))
            return caps[-1]

        monkeypatch.setattr(cv2, "VideoCapture", opening)
        assert len(list(VideoReader(video).frames(after=whole[:390]))) == 10
        assert sum(cap.grab.call_count for cap in caps) < 130

    def test_in_a_file_where_the_jump_does_not_find_them_they_are_counted_from_the_start(self, video: Path) -> None:
        """Without an index, or whose instants repeat: to go on somewhere else would shift all that comes next."""
        whole = list(VideoReader(video).frames())
        elsewhere = [frame.timestamp_ms + 1.0 for frame in whole[:300]]
        assert list(VideoReader(video).frames(after=elsewhere)) == whole[300:]


class TestVideoReaderEffectiveFpsRegression:
    """Regression #23: consumers mixed the source fps with resampled frame indices.

    Symptom: frame indices count the *resampled* stream, but the pipeline used the
    source fps (or the requested target fps) to turn index gaps into seconds, so
    velocities, interpolation and the timeline were off by the resampling step.
    Fix: VideoReader exposes the fps and frame count of the stream it yields.
    """

    @pytest.mark.parametrize(
        ("source_fps", "target_fps", "expected"),
        [
            (30.0, 5.0, 5.0),     # step 6
            (30.0, 25.0, 30.0),   # target above source: every frame
            (50.0, 25.0, 25.0),   # step 2
            (25.0, 10.0, 12.5),   # round(2.5) == 2
            (29.97, 30.0, 29.97), # NTSC, no resampling
        ],
    )
    def test_effective_fps_matches_yielded_stream(
        self, tmp_path: Path, source_fps: float, target_fps: float, expected: float
    ) -> None:
        fake_video = tmp_path / "fake.mp4"
        fake_video.write_bytes(b"dummy")
        cap_mock = _make_mock_cap(n_frames=60, source_fps=source_fps)

        with patch("cv2.VideoCapture", return_value=cap_mock):
            reader = VideoReader(path=fake_video, target_fps=target_fps)
            assert reader.effective_fps == pytest.approx(expected)

    @pytest.mark.parametrize(("n_frames", "expected"), [(60, 10), (61, 11), (0, 0)])
    def test_effective_total_frames_counts_yielded_frames(
        self, tmp_path: Path, n_frames: int, expected: int
    ) -> None:
        fake_video = tmp_path / "fake.mp4"
        fake_video.write_bytes(b"dummy")

        with patch(
            "cv2.VideoCapture",
            side_effect=lambda _p: _make_mock_cap(n_frames=n_frames, source_fps=30.0),
        ):
            reader = VideoReader(path=fake_video, target_fps=5.0)
            assert reader.effective_total_frames == expected
            assert len(list(reader.frames())) == expected


class TestFramePreprocessor:
    """FramePreprocessor must resize frames and compute accurate scale factors."""

    def _make_video_frame(self, width: int = 1280, height: int = 720) -> object:
        from playreveal.ingestion.video_reader import VideoFrame

        return VideoFrame(
            index=0,
            timestamp_ms=0.0,
            bgr=np.zeros((height, width, 3), dtype=np.uint8),
        )

    def test_process_resizes_to_target(self) -> None:
        from playreveal.ingestion.preprocessor import FramePreprocessor

        preprocessor = FramePreprocessor(target_size=(640, 360))
        frame = self._make_video_frame(width=1280, height=720)

        result = preprocessor.process(frame)

        assert result.bgr_resized.shape == (360, 640, 3)

    def test_process_scale_x_is_correct(self) -> None:
        from playreveal.ingestion.preprocessor import FramePreprocessor

        # source 1280 → target 640: scale_x = 1280/640 = 2.0
        preprocessor = FramePreprocessor(target_size=(640, 360))
        frame = self._make_video_frame(width=1280, height=720)

        result = preprocessor.process(frame)

        assert result.scale_x == pytest.approx(2.0)

    def test_process_scale_y_is_correct(self) -> None:
        from playreveal.ingestion.preprocessor import FramePreprocessor

        # source 720 → target 360: scale_y = 720/360 = 2.0
        preprocessor = FramePreprocessor(target_size=(640, 360))
        frame = self._make_video_frame(width=1280, height=720)

        result = preprocessor.process(frame)

        assert result.scale_y == pytest.approx(2.0)

    def test_process_preserves_source_frame(self) -> None:
        from playreveal.ingestion.preprocessor import FramePreprocessor

        preprocessor = FramePreprocessor(target_size=(640, 360))
        frame = self._make_video_frame()

        result = preprocessor.process(frame)

        assert result.source_frame is frame

    def test_process_non_standard_aspect_ratio(self) -> None:
        """Scale factors must be computed independently for x and y."""
        from playreveal.ingestion.preprocessor import FramePreprocessor

        # source 1920×1080 → target 320×240 (different aspect ratio)
        preprocessor = FramePreprocessor(target_size=(320, 240))
        frame = self._make_video_frame(width=1920, height=1080)

        result = preprocessor.process(frame)

        assert result.scale_x == pytest.approx(1920 / 320)
        assert result.scale_y == pytest.approx(1080 / 240)
        assert result.bgr_resized.shape == (240, 320, 3)
