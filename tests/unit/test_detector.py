"""Unit tests for the YOLOv8 detector wrapper."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from playreveal.detection.detector import PlayerDetector
from playreveal.ingestion.preprocessor import ProcessedFrame
from playreveal.ingestion.video_reader import VideoFrame

pytestmark = pytest.mark.unit


def _make_processed_frame(
    frame_idx: int = 0, ts_ms: float = 0.0
) -> ProcessedFrame:
    bgr = np.zeros((720, 1280, 3), dtype=np.uint8)
    vf = VideoFrame(index=frame_idx, timestamp_ms=ts_ms, bgr=bgr)
    return ProcessedFrame(
        source_frame=vf,
        bgr_resized=bgr,
        scale_x=1.0,
        scale_y=1.0,
    )


class TestPlayerDetector:
    def test_returns_empty_batch_when_no_detections(self, yolo_mock, sample_config) -> None:
        detector = PlayerDetector(
            model_path=sample_config.model_path,
            confidence_threshold=sample_config.confidence_threshold,
            device=sample_config.device,
        )
        batch = detector.detect(_make_processed_frame())
        assert batch.detections == []

    def test_returns_empty_batch_on_model_error(self, sample_config) -> None:
        """Detector must be fail-safe: errors produce empty batches."""
        error_model = MagicMock()
        error_model.predict.side_effect = RuntimeError("GPU OOM")
        with patch("ultralytics.YOLO", return_value=error_model):
            detector = PlayerDetector(
                model_path=sample_config.model_path,
                confidence_threshold=sample_config.confidence_threshold,
                device=sample_config.device,
            )
            batch = detector.detect(_make_processed_frame())
        assert batch.detections == []

    def test_batch_frame_idx_and_timestamp(self, yolo_mock, sample_config) -> None:
        detector = PlayerDetector(
            model_path=sample_config.model_path,
            confidence_threshold=sample_config.confidence_threshold,
            device=sample_config.device,
        )
        frame = _make_processed_frame(frame_idx=5, ts_ms=200.0)
        batch = detector.detect(frame)
        assert batch.frame_idx == 5
        assert batch.timestamp_ms == pytest.approx(200.0)

    def test_model_loaded_lazily(self, sample_config) -> None:
        """YOLO constructor must not be called until first detect()."""
        call_log: list[str] = []

        class TrackingMock(MagicMock):
            def __init__(self, *args, **kwargs):  # type: ignore[override]
                super().__init__(*args, **kwargs)
                call_log.append("constructed")
                self.predict.return_value = []

        with patch("ultralytics.YOLO", TrackingMock):
            detector = PlayerDetector(
                model_path=sample_config.model_path,
                confidence_threshold=sample_config.confidence_threshold,
                device=sample_config.device,
            )
            assert call_log == [], "YOLO must not be constructed at init time"
            detector.detect(_make_processed_frame())
            assert len(call_log) == 1
