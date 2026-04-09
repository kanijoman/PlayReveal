"""Functional tests for Phase1Pipeline — runs full pipeline with mocked detector."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from playreveal.pipeline.phase1 import Phase1Pipeline

pytestmark = pytest.mark.functional


def _make_video_file(tmp_path: Path) -> Path:
    """Create a minimal dummy video file using OpenCV."""
    import cv2

    video_path = tmp_path / "videos" / "test_game.mp4"
    video_path.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, 25.0, (1280, 720))
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[:, :] = (34, 139, 34)  # green court

    for _ in range(50):
        writer.write(frame)
    writer.release()
    return video_path


class TestPhase1PipelineEndToEnd:
    def test_pipeline_succeeds_with_empty_detections(self, sample_config, tmp_path) -> None:
        """Pipeline must complete and return success=True even with no detections."""
        video_path = _make_video_file(tmp_path)

        # Mock YOLO to return empty results
        mock_result = MagicMock()
        mock_result.boxes = None
        mock_model = MagicMock()
        mock_model.predict.return_value = [mock_result]

        with patch("ultralytics.YOLO", return_value=mock_model):
            pipeline = Phase1Pipeline(config=sample_config)
            result = pipeline.run(video_path)

        assert result.success is True
        assert result.quality_report is not None

    def test_pipeline_creates_output_files(self, sample_config, tmp_path) -> None:
        """Pipeline must write timeline .json file to the output directory."""
        video_path = _make_video_file(tmp_path)

        mock_result = MagicMock()
        mock_result.boxes = None
        mock_model = MagicMock()
        mock_model.predict.return_value = [mock_result]

        with patch("ultralytics.YOLO", return_value=mock_model):
            pipeline = Phase1Pipeline(config=sample_config)
            result = pipeline.run(video_path)

        assert result.timeline_path is not None
        assert result.timeline_path.exists()

    def test_pipeline_handles_missing_homography_gracefully(
        self, sample_config, tmp_path
    ) -> None:
        """Without homography_points_path, pipeline still succeeds (court coords = 0,0)."""
        assert sample_config.homography_points_path is None  # default fixture has none

        video_path = _make_video_file(tmp_path)

        mock_result = MagicMock()
        mock_result.boxes = None
        mock_model = MagicMock()
        mock_model.predict.return_value = [mock_result]

        with patch("ultralytics.YOLO", return_value=mock_model):
            pipeline = Phase1Pipeline(config=sample_config)
            result = pipeline.run(video_path)

        assert result.success is True
        # Missing homography should be recorded as a warning, not an error that breaks things
        assert any("homography" in e.lower() for e in result.errors)

    def test_pipeline_returns_failure_on_missing_video(self, sample_config) -> None:
        """A missing video file should return success=False with an error recorded."""
        pipeline = Phase1Pipeline(config=sample_config)
        result = pipeline.run(Path("/nonexistent/path/video.mp4"))
        assert result.success is False
        assert len(result.errors) > 0
