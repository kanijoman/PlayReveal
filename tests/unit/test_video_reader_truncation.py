"""A truncated or unreadable video must not pass as the whole game (#109)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from playreveal.ingestion.video_reader import VideoReader, VideoReadError

pytestmark = pytest.mark.unit

N_FRAMES = 100


def make_avi(path: Path, n_frames: int = N_FRAMES, *, keep: float = 1.0) -> Path:
    """MJPG AVI of noise frames; *keep* < 1 cuts the file there (an interrupted recording)."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (320, 180))
    rng = np.random.default_rng(0)
    for _ in range(n_frames):
        writer.write(rng.integers(0, 255, (180, 320, 3), dtype=np.uint8))
    writer.release()
    if keep < 1.0:
        data = path.read_bytes()
        path.write_bytes(data[: int(len(data) * keep)])
    return path


class TestTruncatedVideo:
    def test_a_cut_recording_reports_what_it_delivered_regression(self, tmp_path: Path) -> None:
        """Symptom: a 100-frame AVI cut at 60 % gave 61 frames and the timeline said 100."""
        reader = VideoReader(make_avi(tmp_path / "cut.avi", keep=0.6), target_fps=25.0)
        delivered = sum(1 for _ in reader.frames())
        assert 0 < delivered < N_FRAMES
        assert reader.frames_delivered == delivered
        assert reader.missing_source_frames == N_FRAMES - delivered
        assert reader.missing_ratio == pytest.approx((N_FRAMES - delivered) / N_FRAMES)

    def test_a_complete_video_misses_nothing(self, tmp_path: Path) -> None:
        reader = VideoReader(make_avi(tmp_path / "ok.avi"), target_fps=25.0)
        delivered = sum(1 for _ in reader.frames())
        assert (delivered, reader.missing_source_frames, reader.missing_ratio) == (N_FRAMES, 0, 0.0)

    def test_resampled_stream_counts_delivered_frames_not_source_frames(self, tmp_path: Path) -> None:
        reader = VideoReader(make_avi(tmp_path / "ok.avi"), target_fps=12.5)
        delivered = sum(1 for _ in reader.frames())
        assert delivered == reader.frames_delivered == reader.effective_total_frames == 50
        assert reader.missing_source_frames == 0

    def test_container_without_frame_count_cannot_be_judged(self) -> None:
        """A live .ts reports 0 frames: no expectation, so no shortfall."""
        reader = VideoReader.__new__(VideoReader)
        reader._source_frames_read = 40
        reader._expected_source_frames = 0
        assert reader.missing_ratio == 0.0


class TestMissingFps:
    def test_container_without_fps_fails_readably_instead_of_assuming_25_regression(self, tmp_path: Path) -> None:
        video = tmp_path / "nofps.mp4"
        video.write_bytes(b"x")
        cap = MagicMock()
        cap.isOpened.return_value = True
        cap.get.return_value = 0.0
        with patch("playreveal.ingestion.video_reader.cv2.VideoCapture", return_value=cap):
            with pytest.raises(VideoReadError, match="fps"):
                _ = VideoReader(video, target_fps=25.0).metadata
