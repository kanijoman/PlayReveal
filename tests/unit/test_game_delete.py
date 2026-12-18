"""Deleting a game (DELETE /games/{id}) is safe and keeps the row and the folder consistent (#102).

Symptom: the row was deleted and committed before the files; if removing the folder failed (on Windows,
a video still open by an analysis) the API answered 500 and left an orphan folder. It also deleted a game
that was being analysed or whose colour extraction was running, under the background task's feet.
Fix: 409 while an analysis or an extraction is running; the folder is moved aside first (a failure leaves
the game intact with a readable error), then the row goes, then the moved folder is removed.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

pytestmark = pytest.mark.unit


def _folder(sample_config, game_id: str) -> Path:
    return sample_config.output_dir / game_id


class TestDeleteGame:
    @pytest.mark.parametrize("status", ["UPLOADED", "TEAM_ASSIGNMENT", "READY", "DONE", "FAILED"])
    def test_removes_the_row_and_the_folder(self, api, sample_config, status) -> None:
        game_id = api.make_game(status)
        resp = api.request("DELETE", f"/games/{game_id}")
        assert resp.status_code == 204, resp.text
        assert api.game(game_id) is None
        assert not _folder(sample_config, game_id).exists()
        assert [p.name for p in sample_config.output_dir.iterdir() if p.name.startswith(".deleting")] == []

    def test_unknown_game_is_404(self, api) -> None:
        assert api.request("DELETE", "/games/nope").status_code == 404

    def test_a_game_being_analysed_cannot_be_deleted(self, api, sample_config) -> None:
        game_id = api.make_game("ANALYZING")
        resp = api.request("DELETE", f"/games/{game_id}")
        assert resp.status_code == 409, resp.text
        assert "ANALYZING" in resp.json()["detail"]
        assert api.game(game_id) is not None
        assert _folder(sample_config, game_id).exists()

    def test_a_game_with_a_running_extraction_cannot_be_deleted(self, api, sample_config) -> None:
        game_id = api.make_game("TEAM_ASSIGNMENT", extraction_status="RUNNING")
        resp = api.request("DELETE", f"/games/{game_id}")
        assert resp.status_code == 409, resp.text
        assert "extraction" in resp.json()["detail"]
        assert api.game(game_id) is not None
        assert _folder(sample_config, game_id).exists()

    def test_files_that_cannot_be_moved_leave_the_game_intact_regression(self, api, sample_config) -> None:
        game_id = api.make_game("READY")
        with patch.object(Path, "rename", side_effect=PermissionError("WinError 32: file in use")):
            resp = api.request("DELETE", f"/games/{game_id}")
        assert resp.status_code == 409, resp.text
        assert "in use" in resp.json()["detail"]
        assert api.game(game_id) is not None
        assert (_folder(sample_config, game_id) / "video.mp4").exists()

    def test_a_failure_removing_the_moved_folder_does_not_undo_the_delete(self, api, sample_config) -> None:
        game_id = api.make_game("READY")
        with patch("playreveal.api.routers.games.shutil.rmtree", side_effect=OSError("busy")):
            resp = api.request("DELETE", f"/games/{game_id}")
        assert resp.status_code == 204, resp.text
        assert api.game(game_id) is None
