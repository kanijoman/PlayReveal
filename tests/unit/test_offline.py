"""No undeclared network: no telemetry, no model downloads (#108)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from playreveal.detection.yolo_detector import PlayerDetector
from playreveal.offline import enforce_offline

pytestmark = pytest.mark.unit

_OFFLINE_VARS = ("YOLO_OFFLINE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")


class TestEnforceOffline:
    def test_sets_every_offline_variable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for var in _OFFLINE_VARS:
            monkeypatch.delenv(var, raising=False)
        enforce_offline()
        assert {os.environ[v] for v in _OFFLINE_VARS} == {"1"}

    def test_an_explicit_choice_is_respected(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("HF_HUB_OFFLINE", "0")
        monkeypatch.delenv("YOLO_OFFLINE", raising=False)
        enforce_offline()
        assert os.environ["HF_HUB_OFFLINE"] == "0"
        assert os.environ["YOLO_OFFLINE"] == "1"

    def test_loading_the_detector_fixes_the_environment_and_silences_ultralytics_regression(
        self, monkeypatch: pytest.MonkeyPatch, mocker: pytest.MonkeyPatch, weights_file: Path
    ) -> None:
        """Symptom: every analysis posted usage events to a third party (sync was on)."""
        for var in _OFFLINE_VARS:
            monkeypatch.delenv(var, raising=False)
        from ultralytics.utils.events import events

        monkeypatch.setattr(events, "enabled", True)
        model = mocker.MagicMock()
        model.names = {0: "person", 32: "sports ball"}
        mocker.patch("ultralytics.YOLO", return_value=model)
        PlayerDetector(model_path=weights_file, device="cpu").load()
        assert os.environ["YOLO_OFFLINE"] == "1"
        assert events.enabled is False


class TestWeightsMustExistLocally:
    """#147: YOLO_OFFLINE does not stop Ultralytics fetching a release name ("yolov8s.pt") that is
    not on disk, so a run could still download 20+ MB from GitHub. The detector checks first."""

    @pytest.mark.parametrize("which", ["model", "ball"])
    def test_missing_weights_fail_before_ultralytics_can_download_regression(
        self, tmp_path: Path, which: str
    ) -> None:
        from unittest.mock import MagicMock, patch

        from playreveal.detection.detector import ModelLoadError

        present = tmp_path / "present.pt"
        present.write_bytes(b"weights")
        absent = tmp_path / "yolov8s.pt"  # a release name Ultralytics would fetch
        detector = PlayerDetector(
            model_path=absent if which == "model" else present,
            ball_model_path=absent if which == "ball" else present,
        )
        with patch("ultralytics.YOLO", return_value=MagicMock()) as yolo:
            with pytest.raises(ModelLoadError, match="yolov8s.pt") as err:
                detector.load()
        assert "download_models" in str(err.value.__cause__)  # the message says how to get them
        loaded = [call.args[0] for call in yolo.call_args_list]
        assert str(absent) not in loaded

    def test_existing_weights_load_normally(self, tmp_path: Path) -> None:
        from unittest.mock import MagicMock, patch

        weights = tmp_path / "basketball.pt"
        weights.write_bytes(b"weights")
        with patch("ultralytics.YOLO", return_value=MagicMock()) as yolo:
            PlayerDetector(model_path=weights).load()
        assert yolo.call_args.args[0] == str(weights)
