"""Unit tests for the team colour extraction flow (playreveal/api/routers/teams.py, playreveal/api/extraction_task.py)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from tests.conftest import force_game

pytestmark = pytest.mark.unit


class TestExtractionMissingWeightsRegression:
    """Regression #24: missing weights silently fell back to pixel sampling.

    Symptom: with the detector weights absent, every frame produced no players and
    the extraction fell back to pixel sampling (or zero centres) and reported DONE.
    Fix: the detector is loaded before sampling and a ModelLoadError ends the task
    with extraction_status=ERROR instead of DONE.
    """

    def test_extraction_raises_model_load_error(self, sample_config, tmp_path) -> None:
        from playreveal.detection.detector import ModelLoadError
        from playreveal.pipeline.color_extraction import extract_colors_with_detection

        cfg = sample_config.model_copy(update={"model_path": tmp_path / "absent.pt"})
        with (
            patch("ultralytics.YOLO", side_effect=FileNotFoundError("absent.pt")),
            pytest.raises(ModelLoadError, match="absent.pt"),
        ):
            extract_colors_with_detection(str(tmp_path / "video.mp4"), cfg, lambda _p: None)

    def test_background_task_marks_error_on_model_load_error(
        self, sample_config, api_client
    ) -> None:
        import asyncio

        from playreveal.detection.detector import ModelLoadError

        async def _run() -> str:
            dest_path = sample_config.output_dir / "g24" / "video.mp4"
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            with (
                patch("playreveal.api.routers.games._save_video"),
                patch("playreveal.config.Phase1Config.game_dir", return_value=dest_path.parent),
            ):
                created = await api_client.post(
                    "/games",
                    data={"name": "Regression #24", "analyzed_team": "BOTH"},
                    files={"video": ("clip.mp4", b"\x00" * 64, "video/mp4")},
                )
            assert created.status_code == 201, created.text
            game_id = created.json()["id"]
            force_game(game_id, status="TEAM_ASSIGNMENT")

            with patch(
                "playreveal.api.extraction_task.extract_colors_with_detection",
                side_effect=ModelLoadError(Path("models/absent.pt"), FileNotFoundError()),
            ):
                resp = await api_client.post(f"/games/{game_id}/teams/extract")
                assert resp.status_code == 202, resp.text
                status = ""
                for _ in range(40):
                    status = (
                        await api_client.get(f"/games/{game_id}/teams/extract-status")
                    ).json()["extraction_status"]
                    if status in ("DONE", "ERROR"):
                        break
                    await asyncio.sleep(0.1)
            return status

        assert asyncio.get_event_loop().run_until_complete(_run()) == "ERROR"
