"""Edge cases of the state machine found in the review of #150 (follow-ups of #99).

Each test reproduces a way a request could still slip through or leave a game in a wrong state.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from playreveal.metrics.quality import QualityReport

pytestmark = pytest.mark.unit

_CENTERS = [[10.0, 200.0, 180.0], [60.0, 180.0, 200.0]]


class TestCalibrationAndExtraction:
    def test_the_calibration_cannot_be_cleared_while_the_colours_are_extracted_regression(self, api) -> None:
        """Symptom: clearing the calibration during an extraction let the finished run move the game back
        to TEAM_ASSIGNMENT without calibration, and the analysis could start uncalibrated."""
        game_id = api.make_game("TEAM_ASSIGNMENT", extraction_status="RUNNING")
        resp = api.request("DELETE", f"/games/{game_id}/calibration")
        assert resp.status_code == 409, resp.text
        assert "extraction" in resp.json()["detail"]

    def test_the_conflict_does_not_blame_an_extraction_that_is_not_in_the_way(self) -> None:
        """A calibration refused during ANALYZING must not say 'extraction running' if the game has
        moved on by the time the reason is read."""
        from playreveal.api.transitions import Action, _reason

        game = SimpleNamespace(status="FAILED", extraction_status="RUNNING")
        # SET_CALIBRATION is not blocked by an extraction: the status simply changed under the request.
        assert "extraction" not in _reason(game, Action.SET_CALIBRATION)  # type: ignore[arg-type]
        blocked = _reason(game, Action.DELETE)  # type: ignore[arg-type]
        assert "extraction" in blocked


class TestCancelBeforePublish:
    def test_a_cancel_accepted_after_the_last_checkpoint_publishes_nothing_regression(self, api) -> None:
        """Symptom: a cancel arriving after the last cancel check still ended DONE, replaced the clusters
        and erased the analysis of a DONE game."""
        from playreveal.api.extraction_task import run_extraction_background
        from playreveal.config import get_config

        game_id = api.make_game("DONE", timeline_path="timeline.json", extraction_status="RUNNING", extraction_run_id="r1")
        api.add_clusters(game_id, ["TEAM_A", "TEAM_B"])

        def finishes_while_cancel_arrives(*_args: object) -> list[list[float]]:
            api.update(game_id, extraction_cancel_requested=True)  # after the last cancel_check
            return _CENTERS

        with patch(
            "playreveal.api.extraction_task.extract_colors_with_detection",
            side_effect=finishes_while_cancel_arrives,
        ):
            run_extraction_background(game_id, api.game(game_id).video_path, get_config(), "r1")
        game = api.game(game_id)
        assert game.extraction_status == "CANCELLED"
        assert game.status.value == "DONE" and game.timeline_path == "timeline.json"
        assert [c.assigned_label.value for c in game.clusters] == ["TEAM_A", "TEAM_B"]


class TestAssignReadiness:
    def test_ready_is_computed_after_the_write_lock_is_taken_regression(self, api) -> None:
        """Symptom: the destination status was computed from clusters read before the claim; a concurrent
        assignment that completed the labels in between left every cluster labelled but the game in
        TEAM_ASSIGNMENT, and the analysis then answered 409."""
        from playreveal.api import transitions
        from playreveal.api.routers import teams

        game_id = api.make_game("TEAM_ASSIGNMENT")
        api.add_clusters(game_id, [None, None])
        real_claim = transitions.claim

        def claim_after_a_rival_assigned_cluster_1(*args: object, **kwargs: object) -> None:
            from playreveal.db.models import TeamCluster, TeamLabel

            with api._factory() as other:  # a concurrent request that commits first
                other.query(TeamCluster).filter_by(game_id=game_id, cluster_index=1).one().assigned_label = (
                    TeamLabel.TEAM_B
                )
                other.commit()
            real_claim(*args, **kwargs)  # type: ignore[arg-type]

        with patch.object(teams, "claim", side_effect=claim_after_a_rival_assigned_cluster_1):
            resp = api.request(
                "POST", f"/games/{game_id}/teams/assign",
                json={"extraction_run_id": None, "assignments": [{"cluster_index": 0, "label": "TEAM_A"}]},
            )
        assert resp.status_code == 200, resp.text
        assert api.game(game_id).status.value == "READY"


class TestAnalysisReportFailure:
    def test_a_failure_saving_the_quality_report_leaves_the_game_failed_regression(self, api) -> None:
        """Symptom: the pipeline succeeded but quality_report.json could not be written; the exception
        escaped the guarded block and the game stayed ANALYZING until the next restart."""
        game_id = api.make_game("READY")
        result = SimpleNamespace(
            success=True, timeline_path="timeline.json", errors=[],
            quality_report=QualityReport(
                video_path="v.mp4", total_frames=1, avg_detections_per_frame=0.0, frames_below_min_players=0,
                track_id_switch_count=0, ball_visibility_ratio=0.0, avg_track_confidence=0.0, lost_track_ratio=0.0),
        )
        with (
            patch("playreveal.pipeline.phase1.Phase1Pipeline.run", return_value=result),
            patch("pathlib.Path.write_text", side_effect=OSError("disk full")),
        ):
            resp = api.request("POST", f"/games/{game_id}/analysis/start")
        game = api.game(game_id)
        assert resp.status_code == 202
        assert game.status.value == "FAILED"
        assert "disk full" in json.loads(game.analysis_errors)[0]
