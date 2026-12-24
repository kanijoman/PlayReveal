"""A failed colour extraction is reported as an error, never as a finished one (#100).

Symptom: any exception of the detection-based extraction (a missing API key, an unreadable video)
was replaced by black clusters ``[0, 0, 0]`` and the run ended as DONE, so the user assigned teams to
three black squares and the analysis used invalid colours. A run that ended in ERROR gave no reason.
Fix: a failure leaves ``extraction_status = "ERROR"`` with a readable ``extraction_error`` and keeps
the previous clusters; the black fill-ins of ``sample_jersey_colors`` are ``ExtractionError``.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

pytestmark = pytest.mark.unit

_EXTRACT = "playreveal.api.extraction_task.extract_colors_with_detection"


def _extract_and_status(api, game_id: str, **params: bool) -> dict:
    resp = api.request("POST", f"/games/{game_id}/teams/extract", params=params)
    assert resp.status_code == 202, resp.text
    return api.request("GET", f"/games/{game_id}/teams/extract-status").json()


class TestFailedExtraction:
    def test_unexpected_error_is_an_error_with_its_reason_not_black_clusters(self, api) -> None:
        game_id = api.make_game("TEAM_ASSIGNMENT")
        with patch(_EXTRACT, side_effect=RuntimeError("ROBOFLOW_API_KEY env var is missing")):
            status = _extract_and_status(api, game_id)
        assert status["extraction_status"] == "ERROR"
        assert "ROBOFLOW_API_KEY env var is missing" in status["extraction_error"]
        assert api.game(game_id).clusters == []

    def test_previous_clusters_survive_a_failed_rerun(self, api) -> None:
        game_id = api.make_game("TEAM_ASSIGNMENT")
        api.add_clusters(game_id, ["TEAM_A", "TEAM_B"])
        with patch(_EXTRACT, side_effect=RuntimeError("boom")):
            status = _extract_and_status(api, game_id)
        assert status["extraction_status"] == "ERROR"
        game = api.game(game_id)
        assert [c.assigned_label.value for c in game.clusters] == ["TEAM_A", "TEAM_B"]
        assert game.status.value == "TEAM_ASSIGNMENT"

    def test_failure_on_a_done_game_keeps_its_analysis(self, api) -> None:
        # Only a successful run discards the analysis: a failed one must not.
        game_id = api.make_game("DONE", timeline_path="timeline.json")
        api.add_clusters(game_id, ["TEAM_A", "TEAM_B"])
        with patch(_EXTRACT, side_effect=RuntimeError("boom")):
            _extract_and_status(api, game_id, discard_analysis=True)
        game = api.game(game_id)
        assert game.status.value == "DONE"
        assert game.timeline_path == "timeline.json"

    def test_missing_weights_report_which_file(self, api) -> None:
        from playreveal.detection.detector import ModelLoadError

        game_id = api.make_game("TEAM_ASSIGNMENT")
        with patch(_EXTRACT, side_effect=ModelLoadError(Path("models/absent.pt"), FileNotFoundError())):
            status = _extract_and_status(api, game_id)
        assert status["extraction_status"] == "ERROR"
        assert "absent.pt" in status["extraction_error"]

    def test_a_new_run_clears_the_previous_error(self, api) -> None:
        game_id = api.make_game("TEAM_ASSIGNMENT")
        with patch(_EXTRACT, side_effect=RuntimeError("boom")):
            _extract_and_status(api, game_id)
        with patch(_EXTRACT, return_value=[[10.0, 200.0, 200.0], [100.0, 200.0, 200.0]]):
            status = _extract_and_status(api, game_id)
        assert status["extraction_status"] == "DONE"
        assert status["extraction_error"] is None

    def test_cancelled_status_is_reported(self, api) -> None:
        from playreveal.pipeline.color_extraction import ExtractionCancelledError

        game_id = api.make_game("TEAM_ASSIGNMENT")
        with patch(_EXTRACT, side_effect=ExtractionCancelledError()):
            status = _extract_and_status(api, game_id)
        assert status["extraction_status"] == "CANCELLED"
        assert status["extraction_error"] is None


class TestPixelSamplingNeverFillsWithBlack:
    def test_unreadable_video_is_an_extraction_error(self, tmp_path) -> None:
        from playreveal.pipeline.color_extraction import ExtractionError, sample_jersey_colors

        with pytest.raises(ExtractionError, match="read"):
            sample_jersey_colors(str(tmp_path / "missing.mp4"), n_frames=5, n_clusters=3)

    def test_video_without_colour_pixels_is_an_extraction_error(self, tmp_path) -> None:
        import cv2
        import numpy as np

        from playreveal.pipeline.color_extraction import ExtractionError, sample_jersey_colors

        path = tmp_path / "grey.avi"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
        for _ in range(20):
            writer.write(np.full((48, 64, 3), 128, dtype=np.uint8))  # no saturation at all
        writer.release()
        with pytest.raises(ExtractionError, match="colou?r"):
            sample_jersey_colors(str(path), n_frames=5, n_clusters=3)
