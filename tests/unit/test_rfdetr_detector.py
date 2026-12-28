"""RF-DETR detector (Apache 2.0), the default one (#158): same contract as the YOLO detector (#16).

The model is faked at the boundary (it weighs hundreds of MB): what is tested is the mapping of COCO
classes, the fail-safe behaviour and the factory.
"""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import supervision as sv
from packaging.requirements import Requirement

from playreveal.config import Phase1Config
from playreveal.detection.detector import ModelLoadError
from playreveal.detection.factory import build_detector
from playreveal.detection.models import DetectionClass
from playreveal.detection.rfdetr_detector import RFDETR_WEIGHTS, RfDetrPlayerDetector
from playreveal.detection.roboflow_detector import RoboflowPlayerDetector
from playreveal.detection.yolo_detector import PlayerDetector
from playreveal.ingestion.preprocessor import ProcessedFrame
from playreveal.ingestion.video_reader import VideoFrame

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[2]
_PERSON, _BALL, _CHAIR = 1, 37, 62  # COCO category ids, as RF-DETR returns them


def _frame(idx: int = 3) -> ProcessedFrame:
    video_frame = VideoFrame(index=idx, timestamp_ms=idx * 40.0, bgr=np.zeros((720, 1280, 3), dtype=np.uint8))
    return ProcessedFrame(source_frame=video_frame, scale_x=1.0, scale_y=1.0)


def _result(rows: list[tuple[float, float, float, float, float, int]]) -> sv.Detections:
    if not rows:
        return sv.Detections.empty()
    arr = np.array(rows, dtype=float)
    return sv.Detections(xyxy=arr[:, :4], confidence=arr[:, 4], class_id=arr[:, 5].astype(int))


def _detector(model: MagicMock, tmp_path: Path, size: str = "small") -> RfDetrPlayerDetector:
    (tmp_path / RFDETR_WEIGHTS[size]).write_bytes(b"weights")
    module = SimpleNamespace(**{f"RFDETR{size.capitalize()}": MagicMock(return_value=model)})
    with patch.dict(sys.modules, {"rfdetr": module}):
        detector = RfDetrPlayerDetector(size=size, confidence_threshold=0.45, device="cpu", weights_dir=tmp_path)
        detector.load()
    return detector


class TestMapping:
    def test_person_and_sports_ball_are_kept_and_other_coco_classes_ignored(self, tmp_path: Path) -> None:
        model = MagicMock()
        model.predict.return_value = [_result([
            (10, 20, 60, 120, 0.9, _PERSON), (300, 300, 320, 320, 0.6, _BALL), (0, 0, 50, 50, 0.99, _CHAIR),
        ])]
        batch = _detector(model, tmp_path).detect(_frame())
        assert [(d.detection_class, d.confidence) for d in batch.detections] == [
            (DetectionClass.PLAYER, 0.9), (DetectionClass.BALL, 0.6)]
        assert (batch.frame_idx, batch.timestamp_ms) == (3, 120.0)
        assert batch.detections[0].bbox.x_min == 10 and batch.detections[0].bbox.y_max == 120

    def test_a_degenerate_box_costs_only_itself(self, tmp_path: Path) -> None:
        model = MagicMock()
        model.predict.return_value = [_result([(10, 20, 10, 120, 0.9, _PERSON), (10, 20, 60, 120, 0.9, _PERSON)])]
        assert len(_detector(model, tmp_path).detect(_frame()).detections) == 1

    def test_the_frame_reaches_the_model_as_rgb_and_the_original_is_untouched_regression(self, tmp_path: Path) -> None:
        """Review of #159: OpenCV frames are BGR and RF-DETR.predict wants RGB; with BGR a red shirt
        was read as blue and every metric of the comparison was measured on swapped channels."""
        model = MagicMock()
        model.predict.return_value = [_result([])]
        frame = _frame()
        frame.source_frame.bgr[:, :] = (10, 20, 30)  # B, G, R
        _detector(model, tmp_path).detect(frame)
        ((image,),), kwargs = model.predict.call_args
        assert tuple(image[0, 0]) == (30, 20, 10) and image.shape == frame.source_frame.bgr.shape
        assert tuple(frame.source_frame.bgr[0, 0]) == (10, 20, 30)
        assert kwargs["include_source_image"] is False  # the original frame is not copied into the result

    def test_the_confidence_threshold_goes_to_the_model(self, tmp_path: Path) -> None:
        model = MagicMock()
        model.predict.return_value = [_result([])]
        _detector(model, tmp_path).detect(_frame())
        assert model.predict.call_args.kwargs["threshold"] == 0.45


class TestFailSafe:
    def test_an_inference_error_gives_an_empty_batch_and_is_counted(self, tmp_path: Path) -> None:
        model = MagicMock()
        model.predict.side_effect = RuntimeError("GPU OOM")
        detector = _detector(model, tmp_path)
        assert detector.detect(_frame()).detections == []
        assert (detector.failures.failed, "GPU OOM" in (detector.failures.first_error or "")) == (1, True)

    def test_weights_that_cannot_load_stop_the_run_with_model_load_error(self, tmp_path: Path) -> None:
        (tmp_path / RFDETR_WEIGHTS["small"]).write_bytes(b"x")
        module = SimpleNamespace(RFDETRSmall=MagicMock(side_effect=OSError("corrupt weights")))
        with patch.dict(sys.modules, {"rfdetr": module}), pytest.raises(ModelLoadError, match="corrupt weights"):
            RfDetrPlayerDetector(size="small", confidence_threshold=0.45, device="cpu", weights_dir=tmp_path).load()

    def test_missing_weights_are_never_downloaded_during_a_run_regression(self, tmp_path: Path) -> None:
        """#108: RF-DETR fetches its checkpoint on first use; a run must fail instead and say how to get it."""
        constructor = MagicMock()
        module = SimpleNamespace(RFDETRSmall=constructor)
        with patch.dict(sys.modules, {"rfdetr": module}), pytest.raises(ModelLoadError, match="fetch_rfdetr_weights"):
            RfDetrPlayerDetector(size="small", confidence_threshold=0.45, device="cpu", weights_dir=tmp_path).load()
        constructor.assert_not_called()

    def test_a_relative_weights_dir_is_resolved_before_the_model_sees_it_regression(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Review of #159: RF-DETR reads a bare file name as its own cache, where it would download."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / RFDETR_WEIGHTS["nano"]).write_bytes(b"x")
        constructor = MagicMock()
        with patch.dict(sys.modules, {"rfdetr": SimpleNamespace(RFDETRNano=constructor)}):
            RfDetrPlayerDetector(size="nano", confidence_threshold=0.45, device="cpu", weights_dir=Path(".")).load()
        given = Path(constructor.call_args.kwargs["pretrain_weights"])
        assert given.is_absolute() and given == (tmp_path / RFDETR_WEIGHTS["nano"]).resolve()

    def test_the_checkpoint_goes_to_the_model_so_it_does_not_look_for_another(self, tmp_path: Path) -> None:
        constructor = MagicMock()
        (tmp_path / RFDETR_WEIGHTS["nano"]).write_bytes(b"x")
        with patch.dict(sys.modules, {"rfdetr": SimpleNamespace(RFDETRNano=constructor)}):
            RfDetrPlayerDetector(size="nano", confidence_threshold=0.45, device="cpu", weights_dir=tmp_path).load()
        assert constructor.call_args.kwargs["pretrain_weights"] == str(tmp_path / RFDETR_WEIGHTS["nano"])


class TestFactory:
    def test_a_plain_install_analyses_with_rfdetr(self) -> None:
        """#158: the default used to need weights of a YOLO that were lost, so no analysis ran without setting it up."""
        detector = build_detector(Phase1Config())
        assert isinstance(detector, RfDetrPlayerDetector) and detector.size == "small"
        project = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
        assert "rfdetr" in {Requirement(needed).name for needed in project["dependencies"]}

    def test_yolo_is_still_there_to_compare_with(self, sample_config: Phase1Config) -> None:
        assert isinstance(build_detector(sample_config.model_copy(update={"detector_backend": "yolo"})), PlayerDetector)

    def test_the_rfdetr_detector_is_of_the_configured_size(self, sample_config: Phase1Config) -> None:
        cfg = sample_config.model_copy(update={"detector_backend": "rfdetr", "rfdetr_size": "nano"})
        detector = build_detector(cfg)
        assert isinstance(detector, RfDetrPlayerDetector) and detector.size == "nano"

    def test_a_roboflow_model_id_still_selects_the_hosted_detector(
        self, sample_config: Phase1Config, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ROBOFLOW_API_KEY", "k")
        cfg = sample_config.model_copy(update={"roboflow_model_id": "proj/1"})
        assert isinstance(build_detector(cfg), RoboflowPlayerDetector)

    def test_roboflow_without_key_fails_loudly(self, sample_config: Phase1Config, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("ROBOFLOW_API_KEY", raising=False)
        with pytest.raises(RuntimeError, match="ROBOFLOW_API_KEY"):
            build_detector(sample_config.model_copy(update={"roboflow_model_id": "proj/1"}))

    @pytest.mark.parametrize("backend", ["yolo", "rfdetr"])
    def test_env_selects_the_backend(self, backend: str, monkeypatch: pytest.MonkeyPatch) -> None:
        import playreveal.config as config

        monkeypatch.setattr(config, "_default_config", None)
        monkeypatch.setenv("PLAYREVEAL_DETECTOR_BACKEND", backend)
        monkeypatch.setenv("PLAYREVEAL_RFDETR_SIZE", "medium")
        monkeypatch.setenv("PLAYREVEAL_MODEL_PATH", "mine.pt")  # said outright, the backend wins over the weights
        try:
            cfg = config.get_config()
            assert (cfg.detector_backend, cfg.rfdetr_size) == (backend, "medium")
        finally:
            config._default_config = None

    def test_yolo_weights_in_the_environment_are_the_ones_used(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """They only fit that detector: with the default one they would be ignored without a word."""
        import playreveal.config as config

        monkeypatch.setattr(config, "_default_config", None)
        monkeypatch.delenv("PLAYREVEAL_DETECTOR_BACKEND", raising=False)
        monkeypatch.setenv("PLAYREVEAL_MODEL_PATH", "mine.pt")
        try:
            assert config.get_config().detector_backend == "yolo"
        finally:
            config._default_config = None

    @pytest.mark.parametrize(("settings", "ignored"), [
        ({}, True), ({"ROBOFLOW_MODEL_ID": "proj/1", "PLAYREVEAL_DETECTOR_BACKEND": "yolo"}, True),
        ({"PLAYREVEAL_DETECTOR_BACKEND": "yolo"}, False), ({"PLAYREVEAL_MODEL_PATH": "mine.pt"}, False),
    ])
    def test_a_ball_model_that_nobody_will_use_is_said_regression(
        self, settings: dict[str, str], ignored: bool, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """With RF-DETR as the default detector, the ball model of the environment did nothing, without a word."""
        import playreveal.config as config

        monkeypatch.setattr(config, "_default_config", None)
        for name in ("PLAYREVEAL_DETECTOR_BACKEND", "PLAYREVEAL_MODEL_PATH", "ROBOFLOW_MODEL_ID"):
            monkeypatch.setenv(name, settings.get(name, ""))  # empty and not absent: a .env would fill it in
        monkeypatch.setenv("PLAYREVEAL_BALL_MODEL_PATH", "ball.pt")
        try:
            config.get_config()
        finally:
            config._default_config = None
        assert ("PLAYREVEAL_BALL_MODEL_PATH" in caplog.text) is ignored
