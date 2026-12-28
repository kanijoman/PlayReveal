"""No undeclared network: no telemetry, no model downloads, and CLIP is loaded once (#108)."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pytest

from playreveal.db.models import TeamLabel
from playreveal.detection.yolo_detector import PlayerDetector
from playreveal.identification import team_clusterer as tc
from playreveal.identification.models import JerseyColor
from playreveal.offline import enforce_offline
from tests.conftest import force_game

pytestmark = pytest.mark.unit

_COLOR = JerseyColor(h_mean=10.0, s_mean=200.0, v_mean=180.0, h_std=0.0)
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


def _transformers():  # noqa: ANN202
    import transformers

    return transformers


class _Loads:
    """Counts how often the 580 MB fashion-CLIP would be loaded and with which arguments."""

    def __init__(self) -> None:
        self.count = 0
        self.kwargs: dict[str, object] = {}


@pytest.fixture()
def fake_clip(monkeypatch: pytest.MonkeyPatch) -> _Loads:
    """Boundary double: from_pretrained returns a light model whose best prompt is the last one."""
    import torch

    loads = _Loads()

    class _Out:
        logits_per_image = torch.tensor([[0.0, 0.0, 0.0, 9.0]])

    def load_model(_model_id: str, **kwargs: object):  # noqa: ANN202
        loads.count += 1
        loads.kwargs = kwargs
        return lambda **_inputs: _Out()

    def load_processor(_model_id: str, **kwargs: object):  # noqa: ANN202
        loads.count += 1
        loads.kwargs = kwargs
        return lambda **_inputs: {}

    monkeypatch.setattr(_transformers().CLIPModel, "from_pretrained", load_model, raising=False)
    monkeypatch.setattr(_transformers().CLIPProcessor, "from_pretrained", load_processor, raising=False)
    tc.reset_clip_cache()
    return loads


class TestClipIsLoadedOnce:
    def test_concurrent_first_requests_load_the_model_once_regression(
        self, fake_clip, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Symptom: two simultaneous GET /teams (sync endpoints run in a thread pool) both loaded
        580 MB because the cache check and the load were not atomic."""
        import threading
        import time

        original = _transformers().CLIPModel.from_pretrained

        def slow_model(model_id: str, **kwargs: object):  # noqa: ANN202
            time.sleep(0.05)  # widen the race window
            return original(model_id, **kwargs)

        monkeypatch.setattr(_transformers().CLIPModel, "from_pretrained", slow_model, raising=False)
        threads = [threading.Thread(target=tc._load_clip, daemon=True) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)
        assert fake_clip.count == 2

    def test_repeated_suggestions_load_the_model_once_and_offline_regression(self, fake_clip) -> None:
        """Symptom: every GET /teams reloaded 580 MB per cluster (about 2 s each) and asked the Hub."""
        for _ in range(4):
            label, conf = tc.TeamClusterer.suggest_label(_COLOR)
        assert label == TeamLabel.OTHER and conf > 0.9
        assert fake_clip.count == 2  # one processor + one model, however many suggestions
        assert fake_clip.kwargs == {"local_files_only": True}

    def test_a_failing_load_is_reported_once_and_returns_nothing_regression(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Symptom: failures were swallowed at debug level, so the web silently lost the suggestion."""
        calls = {"n": 0}

        def boom(*_a: object, **_k: object):  # noqa: ANN202
            calls["n"] += 1
            raise OSError("not in the local cache")

        monkeypatch.setattr(_transformers().CLIPModel, "from_pretrained", boom, raising=False)
        monkeypatch.setattr(_transformers().CLIPProcessor, "from_pretrained", boom, raising=False)
        tc.reset_clip_cache()
        with caplog.at_level(logging.WARNING, logger="playreveal.identification.team_clusterer"):
            results = [tc.suggest_label_safe(_COLOR) for _ in range(3)]
        assert results == [None, None, None]
        assert calls["n"] == 1, "a failed load must not be retried on every request"
        assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 1


class TestSuggestionReachesTheResponse:
    def test_get_teams_returns_the_suggestion_without_loading_a_model(self, sample_config, api_client) -> None:
        """The api_client fixture simulates the suggestion at the boundary: no 580 MB load in a unit test."""
        import asyncio
        from unittest.mock import patch

        async def _run() -> list[dict]:
            dest = sample_config.output_dir / "g108" / "video.mp4"
            dest.parent.mkdir(parents=True, exist_ok=True)
            with (
                patch("playreveal.api.routers.games._save_video"),
                patch("playreveal.config.Phase1Config.game_dir", return_value=dest.parent),
            ):
                created = await api_client.post(
                    "/games", data={"name": "g", "analyzed_team": "BOTH"},
                    files={"video": ("clip.mp4", b"\x00" * 64, "video/mp4")},
                )
            game_id = created.json()["id"]
            force_game(game_id, status="TEAM_ASSIGNMENT")
            centers = [[10.0, 200.0, 180.0], [60.0, 180.0, 200.0], [120.0, 220.0, 210.0]]
            with patch("playreveal.api.extraction_task.extract_colors_with_detection", return_value=centers):
                await api_client.post(f"/games/{game_id}/teams/extract")
                for _ in range(40):
                    status = await api_client.get(f"/games/{game_id}/teams/extract-status")
                    if status.json()["extraction_status"] in ("DONE", "ERROR"):
                        break
                    await asyncio.sleep(0.1)
            return (await api_client.get(f"/games/{game_id}/teams")).json()["clusters"]

        clusters = asyncio.get_event_loop().run_until_complete(_run())
        assert len(clusters) == 3
        assert {c["suggested_label"] for c in clusters} == {"TEAM_A"}
        assert {c["suggestion_confidence"] for c in clusters} == {0.9}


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
