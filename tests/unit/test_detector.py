"""Unit tests for the YOLOv8 detector wrapper."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from playreveal.detection.yolo_detector import PlayerDetector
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
                self.predict.side_effect = lambda pictures, **_: [MagicMock(boxes=None) for _ in pictures]

        with patch("ultralytics.YOLO", TrackingMock):
            detector = PlayerDetector(
                model_path=sample_config.model_path,
                confidence_threshold=sample_config.confidence_threshold,
                device=sample_config.device,
            )
            assert call_log == [], "YOLO must not be constructed at init time"
            detector.detect(_make_processed_frame())
            assert len(call_log) == 1


@pytest.fixture()
def ball_weights(tmp_path: Path) -> Path:
    path = tmp_path / "basketball_ball.pt"
    path.write_bytes(b"not real weights")
    return path


class TestDualModelDetector:
    """MODEL-01: PlayerDetector must merge BALL detections from a secondary ball model.

    Bug: no support for a dedicated ball detection model — ball visibility was 1.27%
    with the generic yolov8n.pt model.
    Fix: optional ball_model_path parameter; when set a second YOLO inference pass
    is run and BALL detections from the secondary model are merged into the batch.
    """

    def _make_ball_box(self, frame_idx: int = 0) -> MagicMock:
        """Return a mock YOLO box representing a ball detection."""
        import torch

        box = MagicMock()
        box.cls = torch.tensor([0])       # class 0 in the ball model = "Ball"
        box.conf = torch.tensor([0.85])
        box.xyxy = [torch.tensor([100.0, 200.0, 130.0, 230.0])]
        return box

    def test_ball_detections_from_secondary_model_are_merged(
        self, sample_config, ball_weights
    ) -> None:
        """When ball_model_path is set, BALL detections from it appear in the batch."""
        from playreveal.detection.models import DetectionClass

        # Primary model: finds no detections
        primary_result = MagicMock()
        primary_result.boxes = None

        # Secondary ball model: finds one ball
        ball_result = MagicMock()
        ball_result.boxes = [self._make_ball_box()]

        primary_model = MagicMock()
        primary_model.predict.return_value = [primary_result]
        primary_model.names = {0: "person"}

        ball_model = MagicMock()
        ball_model.predict.return_value = [ball_result]
        ball_model.names = {0: "Ball"}

        call_order: list[str] = []

        def yolo_factory(path: str) -> MagicMock:
            if path.endswith("_ball.pt"):
                call_order.append("ball")
                return ball_model
            call_order.append("primary")
            return primary_model

        with patch("ultralytics.YOLO", side_effect=yolo_factory):
            detector = PlayerDetector(
                model_path=sample_config.model_path,
                confidence_threshold=0.3,
                device="cpu",
                ball_model_path=ball_weights,
            )
            batch = detector.detect(_make_processed_frame())

        ball_dets = [d for d in batch.detections if d.detection_class == DetectionClass.BALL]
        assert len(ball_dets) == 1, "Expected exactly one BALL detection from secondary model"
        assert ball_dets[0].confidence == pytest.approx(0.85, abs=0.01)

    def test_no_ball_model_path_uses_single_model(self, yolo_mock, sample_config) -> None:
        """Without ball_model_path the detector behaves exactly as before (no regression)."""
        detector = PlayerDetector(
            model_path=sample_config.model_path,
            confidence_threshold=sample_config.confidence_threshold,
            device=sample_config.device,
            ball_model_path=None,
        )
        batch = detector.detect(_make_processed_frame())
        assert batch.detections == []
        # Primary model called exactly once
        assert yolo_mock.predict.call_count == 1

    def test_secondary_model_non_ball_detections_are_discarded(
        self, sample_config, ball_weights
    ) -> None:
        """If the ball model happens to detect a non-ball class, it must be ignored."""
        import torch

        from playreveal.detection.models import DetectionClass

        # Ball model returns a "person" class (id=0) with names={0: "person"}
        person_box = MagicMock()
        person_box.cls = torch.tensor([0])
        person_box.conf = torch.tensor([0.90])
        person_box.xyxy = [torch.tensor([50.0, 50.0, 100.0, 200.0])]

        ball_result = MagicMock()
        ball_result.boxes = [person_box]
        ball_model = MagicMock()
        ball_model.predict.return_value = [ball_result]
        ball_model.names = {0: "person"}   # not a ball keyword → discarded

        primary_result = MagicMock()
        primary_result.boxes = None
        primary_model = MagicMock()
        primary_model.predict.return_value = [primary_result]
        primary_model.names = {0: "person"}

        def yolo_factory(path: str) -> MagicMock:
            return ball_model if path.endswith("_ball.pt") else primary_model

        with patch("ultralytics.YOLO", side_effect=yolo_factory):
            detector = PlayerDetector(
                model_path=sample_config.model_path,
                confidence_threshold=0.3,
                device="cpu",
                ball_model_path=ball_weights,
            )
            batch = detector.detect(_make_processed_frame())

        ball_dets = [d for d in batch.detections if d.detection_class == DetectionClass.BALL]
        assert ball_dets == [], "Non-ball detections from secondary model must be discarded"


class TestModelLoadFailsFastRegression:
    """Regression #24: missing or corrupt weights produced an empty analysis.

    Symptom: the model loaded lazily inside detect(), whose blanket except turned
    the load error into an empty batch on every frame, so the analysis "succeeded"
    with no detections. Fix: PlayerDetector.load() loads every configured model up
    front and raises ModelLoadError naming the weights path.
    """

    @pytest.mark.parametrize("error", [FileNotFoundError("missing"), RuntimeError("corrupt")])
    def test_load_raises_model_load_error_naming_the_path(
        self, error: Exception, weights_file: Path
    ) -> None:
        """The weights exist (a missing file is test_offline.py's case): the constructor fails."""
        from playreveal.detection.detector import ModelLoadError

        detector = PlayerDetector(model_path=weights_file)
        with (
            patch("ultralytics.YOLO", side_effect=error),
            pytest.raises(ModelLoadError, match="yolov8n.pt") as raised,
        ):
            detector.load()
        assert raised.value.__cause__ is error

    def test_load_raises_when_only_the_ball_model_fails(self, weights_file, ball_weights) -> None:
        from playreveal.detection.detector import ModelLoadError

        good_model = MagicMock()

        def _yolo(path: str) -> MagicMock:
            if path.endswith("_ball.pt"):
                raise FileNotFoundError(path)
            return good_model

        detector = PlayerDetector(
            model_path=weights_file,
            ball_model_path=ball_weights,
        )
        with (
            patch("ultralytics.YOLO", side_effect=_yolo),
            pytest.raises(ModelLoadError, match="basketball_ball.pt"),
        ):
            detector.load()

    def test_load_is_idempotent(self, yolo_mock, weights_file) -> None:
        with patch("ultralytics.YOLO", return_value=yolo_mock) as yolo:
            detector = PlayerDetector(model_path=weights_file)
            detector.load()
            detector.load()
            detector.detect(_make_processed_frame())
        assert yolo.call_count == 1
