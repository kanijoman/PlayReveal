"""The game's state machine is enforced in one place, atomically (#99).

Every endpoint that changes the state of a game asks ``playreveal/api/transitions.py`` first: a
request that does not fit the state is a 409 with a readable reason, and the check and the change
are one ``UPDATE ... WHERE status IN (...)``, so two requests cannot both win.
"""

from __future__ import annotations

import json
from unittest.mock import patch

import numpy as np
import pytest

pytestmark = pytest.mark.unit

_POINTS = [
    {"pixel_x": 100, "pixel_y": 100, "court_x_m": 0.0, "court_y_m": 0.0},
    {"pixel_x": 1180, "pixel_y": 100, "court_x_m": 28.0, "court_y_m": 0.0},
    {"pixel_x": 1180, "pixel_y": 620, "court_x_m": 28.0, "court_y_m": 15.0},
    {"pixel_x": 100, "pixel_y": 620, "court_x_m": 0.0, "court_y_m": 15.0},
]
_CENTERS = [[10.0, 200.0, 180.0], [60.0, 180.0, 200.0], [120.0, 220.0, 210.0]]
_FRAME = np.zeros((720, 1280, 3), dtype=np.uint8)
_KNOWN = {"discard_analysis": True}  # what a request says when the user knows that it discards the analysis


@pytest.fixture()
def no_pipeline():
    """The analysis task is out of scope here: it would run the whole pipeline."""
    with patch("playreveal.api.routers.analysis._run_pipeline_task") as task:
        yield task


@pytest.fixture()
def extraction():
    with patch("playreveal.api.extraction_task.extract_colors_with_detection", return_value=_CENTERS) as fn:
        yield fn


class TestStartAnalysis:
    def test_it_claims_the_game_before_the_task_runs_and_a_second_start_is_refused_regression(
        self, api, no_pipeline
    ) -> None:
        """Symptom: ANALYZING was written by the background task, so two quick starts (two tabs)
        both passed the READY check and launched two pipelines."""
        game_id = api.make_game("READY")
        first = api.request("POST", f"/games/{game_id}/analysis/start")
        second = api.request("POST", f"/games/{game_id}/analysis/start")
        assert first.status_code == 202
        assert api.game(game_id).status == "ANALYZING"
        assert second.status_code == 409 and "ANALYZING" in second.json()["detail"]
        assert no_pipeline.call_count == 1

    def test_a_crashing_pipeline_leaves_the_game_failed_not_analyzing_regression(self, api) -> None:
        """Symptom: an exception in the background task left the game ANALYZING for ever."""
        game_id = api.make_game("READY")
        with patch("playreveal.pipeline.phase1.Phase1Pipeline.run", side_effect=RuntimeError("disk full")):
            resp = api.request("POST", f"/games/{game_id}/analysis/start")
        game = api.game(game_id)
        assert resp.status_code == 202
        assert game.status == "FAILED" and "disk full" in json.loads(game.analysis_errors)[0]

    def test_a_failed_analysis_can_be_retried_regression(self, api, no_pipeline) -> None:
        """Symptom: FAILED answered 409 and the web had no way out but deleting the game."""
        game_id = api.make_game("FAILED", analysis_errors=json.dumps(["boom"]), analysis_progress_pct=100.0)
        resp = api.request("POST", f"/games/{game_id}/analysis/start")
        game = api.game(game_id)
        assert resp.status_code == 202
        assert game.status == "ANALYZING" and game.analysis_progress_pct == 0.0
        assert json.loads(game.analysis_errors) == []

    @pytest.mark.parametrize("state", ["UPLOADED", "TEAM_ASSIGNMENT", "ANALYZING", "DONE"])
    def test_other_states_are_refused(self, api, no_pipeline, state: str) -> None:
        game_id = api.make_game(state)
        resp = api.request("POST", f"/games/{game_id}/analysis/start")
        assert resp.status_code == 409
        assert api.game(game_id).status == state
        no_pipeline.assert_not_called()

    def test_it_is_refused_while_the_colours_are_being_extracted(self, api, no_pipeline) -> None:
        game_id = api.make_game("READY", extraction_status="RUNNING")
        resp = api.request("POST", f"/games/{game_id}/analysis/start")
        assert resp.status_code == 409 and "extraction" in resp.json()["detail"]

    def test_an_unknown_game_is_a_404(self, api, no_pipeline) -> None:
        assert api.request("POST", "/games/nope/analysis/start").status_code == 404


class TestAssignTeams:
    def test_it_is_refused_during_the_analysis_regression(self, api) -> None:
        """Symptom: assign during ANALYZING wrote READY and the next `start` launched a second pipeline."""
        game_id = api.make_game("ANALYZING")
        api.add_clusters(game_id, [None, None, None])
        resp = api.request("POST", f"/games/{game_id}/teams/assign", json={
            "extraction_run_id": None,
            "assignments": [{"cluster_index": i, "label": "TEAM_A"} for i in range(3)]})
        assert resp.status_code == 409
        game = api.game(game_id)
        assert game.status == "ANALYZING" and all(c.assigned_label is None for c in game.clusters)

    def test_assigning_every_cluster_makes_the_game_ready(self, api) -> None:
        game_id = api.make_game("TEAM_ASSIGNMENT")
        api.add_clusters(game_id, [None, None, None])
        resp = api.request("POST", f"/games/{game_id}/teams/assign", json={"extraction_run_id": None, "assignments": [
            {"cluster_index": 0, "label": "TEAM_A"}, {"cluster_index": 1, "label": "TEAM_B"},
            {"cluster_index": 2, "label": "REFEREE"}]})
        assert resp.status_code == 200 and api.game(game_id).status == "READY"

    def test_a_game_without_clusters_never_becomes_ready_regression(self, api) -> None:
        """Symptom: all([]) is True, so an empty assignment on a game with no clusters wrote READY."""
        game_id = api.make_game("TEAM_ASSIGNMENT")
        resp = api.request("POST", f"/games/{game_id}/teams/assign", json={
            "extraction_run_id": None,
            "assignments": [{"cluster_index": 0, "label": "TEAM_A"}]})
        assert resp.status_code == 422 and api.game(game_id).status == "TEAM_ASSIGNMENT"

    def test_it_is_refused_while_a_new_extraction_runs(self, api) -> None:
        game_id = api.make_game("READY", extraction_status="RUNNING")
        api.add_clusters(game_id, ["TEAM_A", "TEAM_B", "REFEREE"])
        resp = api.request("POST", f"/games/{game_id}/teams/assign", json={
            "extraction_run_id": None,
            "assignments": [{"cluster_index": 0, "label": "TEAM_B"}]})
        assert resp.status_code == 409


class TestExtraction:
    def test_a_running_extraction_is_not_started_twice_regression(self, api, extraction) -> None:
        """Symptom: a second extract reset the first one's cancel flag: two YOLO runs on the GPU."""
        game_id = api.make_game("TEAM_ASSIGNMENT", extraction_status="RUNNING", extraction_run_id="first")
        resp = api.request("POST", f"/games/{game_id}/teams/extract")
        assert resp.status_code == 409
        assert api.game(game_id).extraction_run_id == "first"
        extraction.assert_not_called()

    def test_cancel_then_relaunch_replaces_the_run_and_the_old_one_publishes_nothing_regression(
        self, api, extraction
    ) -> None:
        """Symptom: cancel + relaunch left both extractions alive; the cancelled one published DONE."""
        from playreveal.api.extraction_task import run_extraction_background

        game_id = api.make_game("TEAM_ASSIGNMENT", extraction_status="RUNNING", extraction_run_id="old")
        assert api.request("POST", f"/games/{game_id}/teams/extract-cancel").status_code == 200
        resp = api.request("POST", f"/games/{game_id}/teams/extract")
        assert resp.status_code == 202
        fresh = api.game(game_id)
        assert fresh.extraction_run_id not in (None, "old") and fresh.extraction_status == "DONE"
        assert len(fresh.clusters) == 3
        # the old task wakes up late: it sees it was replaced, stops and publishes nothing
        from playreveal.config import get_config
        from playreveal.pipeline.color_extraction import ExtractionCancelledError

        def stale_run(_video: str, _cfg: object, _progress: object, cancel_check: object) -> list[list[float]]:
            if cancel_check():  # type: ignore[operator]
                raise ExtractionCancelledError
            return [[0.0, 1.0, 2.0]] * 3

        extraction.side_effect = stale_run

        run_extraction_background(game_id, fresh.video_path, get_config(), "old")
        after = api.game(game_id)
        assert after.extraction_status == "DONE" and after.extraction_run_id == fresh.extraction_run_id
        assert sorted(json.loads(c.dominant_color_hsv)[0] for c in after.clusters) == [10.0, 60.0, 120.0]

    def test_a_stale_run_cannot_publish_even_if_it_finishes_regression(self, api, extraction) -> None:
        from playreveal.api.extraction_task import run_extraction_background
        from playreveal.config import get_config

        game_id = api.make_game("TEAM_ASSIGNMENT", extraction_status="RUNNING", extraction_run_id="current")
        extraction.side_effect = lambda *_a, **_k: [[0.0, 1.0, 2.0]] * 3  # never checks the flag
        run_extraction_background(game_id, api.game(game_id).video_path, get_config(), "stale")
        game = api.game(game_id)
        assert game.extraction_status == "RUNNING" and game.clusters == []

    def test_a_game_just_uploaded_goes_straight_to_its_teams(self, api, extraction) -> None:
        """#20: the analysis finds the court by itself, so nobody has to calibrate before."""
        game_id = api.make_game("UPLOADED")
        assert api.request("POST", f"/games/{game_id}/teams/extract").status_code == 202
        game = api.game(game_id)
        assert game.status == "TEAM_ASSIGNMENT" and len(game.clusters) == 3

    def test_extraction_is_refused_during_the_analysis_regression(self, api, extraction) -> None:
        """Symptom: extract on ANALYZING rewrote the clusters."""
        game_id = api.make_game("ANALYZING")
        resp = api.request("POST", f"/games/{game_id}/teams/extract")
        assert resp.status_code == 409
        extraction.assert_not_called()
        assert api.game(game_id).extraction_status == "IDLE"

    def test_redoing_the_teams_invalidates_a_finished_analysis(self, api, extraction) -> None:
        """Product decision (#99): re-extracting a DONE game redoes the teams and drops the analysis
        that was computed with the old ones."""
        game_id = api.make_game(
            "DONE", timeline_path="t.json", quality_report_path="q.json", analysis_progress_pct=100.0
        )
        api.add_clusters(game_id, ["TEAM_A", "TEAM_B", "REFEREE"])
        assert api.request("POST", f"/games/{game_id}/teams/extract", params=_KNOWN).status_code == 202
        game = api.game(game_id)
        assert game.status == "TEAM_ASSIGNMENT"
        assert game.timeline_path is None and game.quality_report_path is None
        assert all(c.assigned_label is None for c in game.clusters) and len(game.clusters) == 3

    def test_the_clusters_of_a_game_are_unique_by_index_regression(self, api) -> None:
        """Symptom: a double click left 6 clusters (no unique constraint) and assign never reached READY."""
        from sqlalchemy.exc import IntegrityError

        game_id = api.make_game("TEAM_ASSIGNMENT")
        api.add_clusters(game_id, [None])
        with pytest.raises(IntegrityError):
            api.add_clusters(game_id, [None])

    def test_cancel_without_a_running_extraction_is_a_409(self, api) -> None:
        game_id = api.make_game("TEAM_ASSIGNMENT")
        assert api.request("POST", f"/games/{game_id}/teams/extract-cancel").status_code == 409


class TestCalibration:
    def _calibrate(self, api, game_id: str, **params: bool):
        with patch("playreveal.api.routers.calibration._extract_frame", return_value=_FRAME):
            return api.request(
                "POST", f"/games/{game_id}/calibration/control-points", json={"points": _POINTS}, params=params)

    def test_the_calibration_cannot_change_under_a_running_analysis_regression(self, api) -> None:
        """Symptom: control points changed during ANALYZING; the report no longer matched the
        calibration the web showed."""
        game_id = api.make_game("ANALYZING")
        responses = [
            self._calibrate(api, game_id),
            api.request("DELETE", f"/games/{game_id}/calibration"),
            api.request("POST", f"/games/{game_id}/calibration/apply-profile/1"),
        ]
        assert [r.status_code for r in responses] == [409, 409, 409]
        assert api.game(game_id).status == "ANALYZING"

    @pytest.mark.parametrize(("state", "said"), [("DONE", _KNOWN), ("FAILED", {})])
    def test_marking_the_court_of_an_analysed_game_leaves_it_ready_for_another_analysis(
        self, api, state: str, said: dict[str, bool]
    ) -> None:
        """#20: only the analysis says that the court is not found in the video, so it is then when it is marked by
        hand. The old analysis goes, or its report would not match the calibration the web shows (#99)."""
        game_id = api.make_game(state, timeline_path="t.json", quality_report_path="q.json", analysis_progress_pct=100.0,
                                analysis_current_step="done", analysis_errors=json.dumps(["no court"]), analysis_remaining_s=0.0)
        api.add_clusters(game_id, ["TEAM_A", "TEAM_B", "REFEREE"])
        assert self._calibrate(api, game_id, **said).status_code == 200
        game = api.game(game_id)
        assert game.status == "READY" and game.control_point_set is not None
        assert game.timeline_path is None and game.quality_report_path is None
        assert (game.analysis_progress_pct, game.analysis_current_step, game.analysis_errors) == (0.0, "", "[]")
        assert game.analysis_started_at is None and game.analysis_remaining_s is None
        assert [c.assigned_label.value for c in game.clusters] == ["TEAM_A", "TEAM_B", "REFEREE"]

    def test_the_calibration_of_a_finished_analysis_cannot_be_removed(self, api) -> None:
        game_id = api.make_game("DONE")
        assert api.request("DELETE", f"/games/{game_id}/calibration").status_code == 409

    def test_removing_the_calibration_leaves_the_teams_as_they_were_regression(self, api) -> None:
        """Symptom: the game went back to UPLOADED and its labelled teams had to be extracted again."""
        game_id = api.make_game("READY")
        api.add_clusters(game_id, ["TEAM_A", "TEAM_B", "REFEREE"])
        self._calibrate(api, game_id)
        assert api.request("DELETE", f"/games/{game_id}/calibration").status_code == 204
        game = api.game(game_id)
        assert game.status == "READY" and game.control_point_set is None

    def test_a_failed_preview_leaves_the_calibration_unsaved_regression(self, api) -> None:
        """Symptom: the control points were committed before the preview; a 422 from the preview left
        them saved and the game advanced."""
        from fastapi import HTTPException

        game_id = api.make_game("UPLOADED")
        with patch(
            "playreveal.api.routers.calibration._extract_frame",
            side_effect=HTTPException(status_code=422, detail="Cannot extract frame from video"),
        ):
            resp = api.request("POST", f"/games/{game_id}/calibration/control-points", json={"points": _POINTS})
        game = api.game(game_id)
        assert resp.status_code == 422
        assert game.status == "UPLOADED" and game.control_point_set is None

    @pytest.mark.parametrize("state", ["UPLOADED", "TEAM_ASSIGNMENT", "READY"])
    def test_a_calibration_leaves_the_game_where_it_was_even_when_not_verifiable(self, api, state: str) -> None:
        """Four points are a valid calibration to continue with, but not a verified one (#123). It says nothing of
        the teams, which is what the status of a game not analysed yet is about (#20)."""
        game_id = api.make_game(state)
        assert self._calibrate(api, game_id).status_code == 200
        game = api.game(game_id)
        assert game.status == state
        assert game.control_point_set.validated is False


class TestAFinishedAnalysisIsNotLostUnawares:
    """Symptom (review of #198): a page left open while the analysis ran did not know that it had finished, asked
    nothing, and marking the court or extracting the colours threw away half an hour of work."""

    def _request(self, api, game_id: str, what: str, **params: bool):
        with patch("playreveal.api.routers.calibration._extract_frame", return_value=_FRAME):
            return api.request("POST", f"/games/{game_id}/{what}", params=params,
                               json={"points": _POINTS} if what.endswith("control-points") else None)

    def _profile(self, api) -> int:
        from playreveal.db.models import CalibrationProfile

        with api._factory() as session:
            profile = CalibrationProfile(
                name="720p", points_json=json.dumps(_POINTS), homography_matrix_json=json.dumps(np.eye(3).tolist()),
                reprojection_error=0.01, frame_width=1280, frame_height=720)
            session.add(profile)
            session.commit()
            return profile.id

    @pytest.mark.parametrize("what", ["calibration/control-points", "calibration/apply-profile/{profile}", "teams/extract"])
    def test_it_goes_only_if_the_request_says_that_the_user_knows_regression(self, api, extraction, what: str) -> None:
        what = what.format(profile=self._profile(api))
        game_id = api.make_game("DONE", timeline_path="t.json", quality_report_path="q.json", analysis_progress_pct=100.0)
        refused = self._request(api, game_id, what)
        game = api.game(game_id)
        assert refused.status_code == 409 and "finished analysis" in refused.json()["detail"]
        assert (game.status, game.timeline_path, game.quality_report_path) == ("DONE", "t.json", "q.json")
        assert game.control_point_set is None and game.extraction_status == "IDLE"
        extraction.assert_not_called()
        assert self._request(api, game_id, what, **_KNOWN).status_code in (200, 202)
        assert api.game(game_id).timeline_path is None

    def test_not_even_if_it_finishes_while_the_request_is_being_answered(self, api) -> None:
        game_id = api.make_game("READY")

        def meanwhile_it_finishes(*_args: object) -> np.ndarray:
            api.update(game_id, status="DONE", timeline_path="t.json")
            return _FRAME

        with patch("playreveal.api.routers.calibration._extract_frame", side_effect=meanwhile_it_finishes):
            resp = api.request("POST", f"/games/{game_id}/calibration/control-points", json={"points": _POINTS})
        game = api.game(game_id)
        assert resp.status_code == 409 and "finished analysis" in resp.json()["detail"]
        assert (game.status, game.timeline_path, game.control_point_set) == ("DONE", "t.json", None)

    @pytest.mark.parametrize("what", ["calibration/control-points", "teams/extract"])
    def test_saying_so_does_not_open_a_running_analysis(self, api, extraction, what: str) -> None:
        game_id = api.make_game("ANALYZING")
        resp = self._request(api, game_id, what, **_KNOWN)
        assert resp.status_code == 409 and "ANALYZING" in resp.json()["detail"]


class TestRestartReconciliation:
    def test_work_that_died_with_the_process_is_marked_failed_regression(self, api) -> None:
        """Symptom: BackgroundTasks die with the process: ANALYZING and RUNNING stayed forever."""
        from playreveal.api.transitions import reconcile_interrupted

        analysing = api.make_game("ANALYZING")
        extracting = api.make_game("TEAM_ASSIGNMENT", extraction_status="RUNNING", extraction_run_id="x")
        untouched = api.make_game("DONE")
        with api._factory() as session:
            assert reconcile_interrupted(session) == 2
        assert api.game(analysing).status == "FAILED"
        assert "restart" in json.loads(api.game(analysing).analysis_errors)[0]
        game = api.game(extracting)
        assert game.extraction_status == "ERROR" and "restart" in game.extraction_error
        assert game.extraction_run_id is None
        assert api.game(untouched).status == "DONE"
