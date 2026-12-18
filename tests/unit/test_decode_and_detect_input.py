"""The detector sees the original frame and skipped frames are never decoded (#114)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from playreveal.detection.detector import PlayerDetector, RoboflowPlayerDetector
from playreveal.ingestion.preprocessor import FramePreprocessor, ProcessedFrame
from playreveal.ingestion.video_reader import VideoFrame, VideoReader

pytestmark = pytest.mark.unit


def _cap(n_frames: int, fps: float) -> MagicMock:
    """cv2.VideoCapture double that counts grab / retrieve and refuses read()."""
    cap = MagicMock()
    cap.isOpened.return_value = True
    cap.get.side_effect = lambda prop: {
        cv2.CAP_PROP_FPS: fps, cv2.CAP_PROP_FRAME_COUNT: float(n_frames),
        cv2.CAP_PROP_FRAME_WIDTH: 1280.0, cv2.CAP_PROP_FRAME_HEIGHT: 720.0,
    }.get(int(prop), 0.0)
    cap.grab.side_effect = [True] * n_frames + [False]
    cap.retrieve.return_value = (True, np.zeros((720, 1280, 3), dtype=np.uint8))
    cap.read.side_effect = AssertionError("read() decodes every frame: use grab() + retrieve()")
    return cap


class TestSkippedFramesAreNotDecoded:
    def test_only_delivered_frames_are_retrieved_regression(self, tmp_path: Path) -> None:
        """Symptom: a 50 fps broadcast processed at 25 fps decoded and converted the dropped half too."""
        video = tmp_path / "v.mp4"
        video.write_bytes(b"x")
        cap = _cap(n_frames=60, fps=30.0)
        with patch("playreveal.ingestion.video_reader.cv2.VideoCapture", return_value=cap):
            reader = VideoReader(video, target_fps=5.0)  # step 6
            delivered = list(reader.frames())
        assert len(delivered) == 10
        assert cap.grab.call_count == 61  # 60 frames + the failing one that ends the stream
        assert cap.retrieve.call_count == 10
        assert reader.frames_delivered == 10 and reader.missing_source_frames == 0

    def test_a_frame_that_cannot_be_decoded_ends_the_stream_and_counts_as_missing(self, tmp_path: Path) -> None:
        video = tmp_path / "v.mp4"
        video.write_bytes(b"x")
        cap = _cap(n_frames=10, fps=25.0)
        cap.retrieve.side_effect = [(True, np.zeros((720, 1280, 3), dtype=np.uint8))] * 4 + [(False, None)]
        with patch("playreveal.ingestion.video_reader.cv2.VideoCapture", return_value=cap):
            reader = VideoReader(video, target_fps=25.0)
            assert len(list(reader.frames())) == 4
        assert reader.missing_source_frames == 6


def _frame(width: int, height: int, scale: float = 1.0) -> ProcessedFrame:
    bgr = np.zeros((height, width, 3), dtype=np.uint8)
    return ProcessedFrame(source_frame=VideoFrame(index=0, timestamp_ms=0.0, bgr=bgr), scale_x=scale, scale_y=scale)


class TestPreprocessorResizesOnDemand:
    def test_process_does_not_resize_until_the_resized_frame_is_asked_for(self) -> None:
        source = VideoFrame(index=0, timestamp_ms=0.0, bgr=np.zeros((944, 1794, 3), dtype=np.uint8))
        with patch("playreveal.ingestion.preprocessor.cv2.resize", wraps=cv2.resize) as resize:
            processed = FramePreprocessor().process(source)
            assert resize.call_count == 0
            assert processed.bgr_resized.shape == (720, 1280, 3)
            assert processed.bgr_resized is processed.bgr_resized
            assert resize.call_count == 1
        assert (processed.scale_x, processed.scale_y) == (pytest.approx(1794 / 1280), pytest.approx(944 / 720))


class TestLocalDetectorSeesTheOriginalFrame:
    @staticmethod
    def _model(box: list[float]) -> MagicMock:
        item = MagicMock()
        item.xyxy = np.array([box], dtype=np.float32)
        item.conf = np.array([0.9], dtype=np.float32)
        item.cls = np.array([0.0], dtype=np.float32)
        result = MagicMock()
        result.boxes = [item]
        model = MagicMock()
        model.predict.return_value = [result]
        model.names = {0: "person"}
        return model

    def test_predict_gets_the_unsquashed_frame_and_boxes_are_not_rescaled_regression(self) -> None:
        """Symptom: a 400x800 video was squashed to 1280x720 and the boxes scaled back."""
        frame = _frame(400, 800, scale=3.2)  # the old pipeline resized by these factors
        model = self._model([10.0, 20.0, 50.0, 90.0])
        with patch("ultralytics.YOLO", return_value=model):
            batch = PlayerDetector(Path("yolov8n.pt"), device="cpu", imgsz=640).detect(frame)
        args, kwargs = model.predict.call_args
        assert args[0] is frame.source_frame.bgr and args[0].shape == (800, 400, 3)
        assert kwargs["imgsz"] == 640
        box = batch.detections[0].bbox
        assert (box.x_min, box.y_min, box.x_max, box.y_max) == (10.0, 20.0, 50.0, 90.0)

    def test_roboflow_still_sends_the_resized_frame_and_scales_its_boxes_back(self) -> None:
        detector = RoboflowPlayerDetector(model_id="m/1", api_key="k")
        detector._client = MagicMock()
        detector._client.infer.return_value = {
            "predictions": [{"x": 50.0, "y": 100.0, "width": 40.0, "height": 80.0, "confidence": 0.9, "class": "player"}]
        }
        detector.detect(_frame(1280, 720, scale=2.0))
        assert detector._client.infer.call_args.args[0].shape == (360, 640, 3)
        box = detector.detect(_frame(1280, 720, scale=2.0)).detections[0].bbox
        assert (box.x_min, box.x_max) == (60.0, 140.0)
