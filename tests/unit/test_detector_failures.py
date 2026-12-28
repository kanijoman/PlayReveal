"""Detector failure handling (#103): one bad box loses one box, persistent errors are counted."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from playreveal.detection.failures import FailureTally
from playreveal.detection.models import DetectionClass
from playreveal.detection.roboflow_detector import RoboflowPlayerDetector
from playreveal.detection.yolo_detector import PlayerDetector
from tests.conftest import fake_box, fake_yolo
from tests.unit.test_detector import _make_processed_frame

pytestmark = pytest.mark.unit


class TestDegenerateBoxes:
    def test_one_zero_width_box_costs_only_that_box_regression(self, sample_config) -> None:
        """Symptom: a width-0 YOLO box raised ValueError and the whole frame came back empty."""
        boxes = [fake_box([10, 10, 60, 100]), fake_box([200, 50, 200, 120]), fake_box([300, 60, 350, 150])]
        with patch("ultralytics.YOLO", return_value=fake_yolo(lambda _: boxes)):
            detector = PlayerDetector(model_path=sample_config.model_path, device="cpu")
            batch = detector.detect(_make_processed_frame())
        assert [d.detection_class for d in batch.detections] == [DetectionClass.PLAYER] * 2
        assert detector.failures.failed == 0

    def test_roboflow_zero_height_prediction_is_skipped(self) -> None:
        def pred(x: float, h: float) -> dict:
            return {"x": x, "y": 100.0, "width": 40.0, "height": h, "confidence": 0.9, "class": "player"}

        detector = RoboflowPlayerDetector(model_id="m/1", api_key="k")
        detector._client = MagicMock()
        detector._client.infer.return_value = {"predictions": [pred(50, 0.0), pred(150, 80.0)]}
        assert len(detector.detect(_make_processed_frame()).detections) == 1


class TestPersistentInferenceFailure:
    def test_failed_frames_are_counted_with_the_first_error(self, sample_config) -> None:
        model = MagicMock()
        model.predict.side_effect = RuntimeError("CUDA error: device-side assert")
        with patch("ultralytics.YOLO", return_value=model):
            detector = PlayerDetector(model_path=sample_config.model_path, device="cpu")
            for i in range(3):
                assert detector.detect(_make_processed_frame(i)).detections == []
        assert (detector.failures.failed, detector.failures.frames) == (3, 3)
        assert "CUDA error" in (detector.failures.first_error or "")

    def test_roboflow_failures_are_counted(self) -> None:
        detector = RoboflowPlayerDetector(model_id="m/1", api_key="k")
        detector._client = MagicMock()
        detector._client.infer.side_effect = ConnectionError("no route")
        detector.detect(_make_processed_frame())
        assert detector.failures.failed == 1
        assert "no route" in (detector.failures.first_error or "")


class TestFailureTally:
    @pytest.mark.parametrize(
        ("failed", "frames", "ratio"),
        [(0, 0, 0.0), (0, 10, 0.0), (1, 10, 0.1), (10, 10, 1.0)],
    )
    def test_ratio(self, failed: int, frames: int, ratio: float) -> None:
        tally = FailureTally()
        for i in range(frames):
            tally.record(RuntimeError("x") if i < failed else None)
        assert tally.ratio == pytest.approx(ratio)

    def test_first_record_is_flagged_so_only_it_logs_a_traceback(self) -> None:
        tally = FailureTally()
        assert tally.record(RuntimeError("a")) is True
        assert tally.record(RuntimeError("b")) is False
        assert tally.first_error == "RuntimeError: a"
