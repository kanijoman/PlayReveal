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
_FRAME = np.zeros((720, 1280, 3), dtype=np.uint8)
_KNOWN = {"discard_analysis": True}  # what a request says when the user knows that it discards the analysis


@pytest.fixture()
def no_pipeline():
    """The analysis task is out of scope here: it would run the whole pipeline."""
    with patch("playreveal.api.routers.analysis.run_analysis") as task:
        yield task


class TestStartAnalysis:
    def test_it_claims_the_game_before_the_task_runs_and_a_second_start_is_refused_regression(
        self, api, no_pipeline
    ) -> None:
        """Symptom: ANALYZING was written by the background task, so two quick starts (two tabs)
        both passed the check and launched two pipelines."""
        game_id = api.make_game("UPLOADED")
        first = api.request("POST", f"/games/{game_id}/analysis/start")
        second = api.request("POST", f"/games/{game_id}/analysis/start")
        assert first.status_code == 202
        assert api.game(game_id).status == "ANALYZING"
        assert second.status_code == 409 and "ANALYZING" in second.json()["detail"]
        assert no_pipeline.call_count == 1

    def test_a_crashing_pipeline_leaves_the_game_failed_not_analyzing_regression(self, api) -> None:
        """Symptom: an exception in the background task left the game ANALYZING for ever."""
        game_id = api.make_game("UPLOADED")
        with patch("playreveal.pipeline.phase1.Phase1Pipeline.run", side_effect=RuntimeError("disk full")):
            resp = api.request("POST", f"/games/{game_id}/analysis/start")
        game = api.game(game_id)
        assert resp.status_code == 202
        assert game.status == "FAILED" and "disk full" in json.loads(game.analysis_errors)[0]

    def test_a_game_just_uploaded_needs_nothing_else(self, api, no_pipeline) -> None:
        """#219: nobody has to say which colours each team wears before."""
        assert api.request("POST", f"/games/{api.make_game()}/analysis/start").status_code == 202

    def test_one_waits_for_the_one_that_is_running_and_says_so(self, api) -> None:
        """Two at once do not fit in the GPU."""
        import threading

        from playreveal.api.analysis_task import run_analysis
        from playreveal.config import get_config
        from playreveal.pipeline.phase1 import Phase1Result

        first, second = api.make_game("ANALYZING"), api.make_game("ANALYZING", analysis_current_step="starting")
        going, enough, seen = threading.Event(), threading.Event(), []

        def run(_self: object, path: object, **_: object) -> Phase1Result:
            seen.append(str(path))
            going.set()
            assert enough.wait(10)
            return Phase1Result(success=False, errors=["enough"])

        with patch("playreveal.pipeline.phase1.Phase1Pipeline.run", run):
            tasks = [threading.Thread(target=run_analysis, args=(game, get_config())) for game in (first, second)]
            tasks[0].start()
            assert going.wait(10)
            tasks[1].start()
            for _ in range(200):
                if api.game(second).analysis_current_step == "queued":
                    break
                tasks[1].join(0.02)
            assert api.game(second).analysis_current_step == "queued" and len(seen) == 1
            enough.set()
            for task in tasks:
                task.join(10)
        assert len(seen) == 2 and api.game(second).status == "FAILED" and api.game(second).analysis_started_at is not None

    def test_a_failed_analysis_can_be_retried_regression(self, api, no_pipeline) -> None:
        """Symptom: FAILED answered 409 and the web had no way out but deleting the game."""
        game_id = api.make_game("FAILED", analysis_errors=json.dumps(["boom"]), analysis_progress_pct=100.0)
        resp = api.request("POST", f"/games/{game_id}/analysis/start")
        game = api.game(game_id)
        assert resp.status_code == 202
        assert game.status == "ANALYZING" and game.analysis_progress_pct == 0.0
        assert json.loads(game.analysis_errors) == []

    @pytest.mark.parametrize("state", ["ANALYZING", "DONE"])
    def test_other_states_are_refused(self, api, no_pipeline, state: str) -> None:
        game_id = api.make_game(state)
        resp = api.request("POST", f"/games/{game_id}/analysis/start")
        assert resp.status_code == 409
        assert api.game(game_id).status == state
        no_pipeline.assert_not_called()

    def test_an_unknown_game_is_a_404(self, api, no_pipeline) -> None:
        assert api.request("POST", "/games/nope/analysis/start").status_code == 404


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
        assert self._calibrate(api, game_id, **said).status_code == 200
        game = api.game(game_id)
        assert game.status == "UPLOADED" and game.control_point_set is not None
        assert game.timeline_path is None and game.quality_report_path is None
        assert (game.analysis_progress_pct, game.analysis_current_step, game.analysis_errors) == (0.0, "", "[]")
        assert game.analysis_started_at is None and game.analysis_remaining_s is None

    def test_the_calibration_of_a_finished_analysis_cannot_be_removed(self, api) -> None:
        game_id = api.make_game("DONE")
        assert api.request("DELETE", f"/games/{game_id}/calibration").status_code == 409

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

    def test_a_calibration_leaves_the_game_where_it_was_even_when_not_verifiable(self, api) -> None:
        """Four points are a valid calibration to continue with, but not a verified one (#123)."""
        game_id = api.make_game("UPLOADED")
        assert self._calibrate(api, game_id).status_code == 200
        game = api.game(game_id)
        assert game.status == "UPLOADED"
        assert game.control_point_set.validated is False


class TestAFinishedAnalysisIsNotLostUnawares:
    """Symptom (review of #198): a page left open while the analysis ran did not know that it had finished, asked
    nothing, and marking the court threw away half an hour of work."""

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

    @pytest.mark.parametrize("what", ["calibration/control-points", "calibration/apply-profile/{profile}", "analysis/start"])
    def test_it_goes_only_if_the_request_says_that_the_user_knows_regression(self, api, no_pipeline, what: str) -> None:
        what = what.format(profile=self._profile(api))
        game_id = api.make_game("DONE", timeline_path="t.json", quality_report_path="q.json", analysis_progress_pct=100.0)
        refused = self._request(api, game_id, what)
        game = api.game(game_id)
        assert refused.status_code == 409 and "finished analysis" in refused.json()["detail"]
        assert (game.status, game.timeline_path, game.quality_report_path) == ("DONE", "t.json", "q.json")
        assert game.control_point_set is None
        no_pipeline.assert_not_called()
        assert self._request(api, game_id, what, **_KNOWN).status_code in (200, 202)
        assert api.game(game_id).timeline_path is None

    def test_not_even_if_it_finishes_while_the_request_is_being_answered(self, api) -> None:
        game_id = api.make_game("UPLOADED")

        def meanwhile_it_finishes(*_args: object) -> np.ndarray:
            api.update(game_id, status="DONE", timeline_path="t.json")
            return _FRAME

        with patch("playreveal.api.routers.calibration._extract_frame", side_effect=meanwhile_it_finishes):
            resp = api.request("POST", f"/games/{game_id}/calibration/control-points", json={"points": _POINTS})
        game = api.game(game_id)
        assert resp.status_code == 409 and "finished analysis" in resp.json()["detail"]
        assert (game.status, game.timeline_path, game.control_point_set) == ("DONE", "t.json", None)

    @pytest.mark.parametrize("what", ["calibration/control-points", "analysis/start"])
    def test_saying_so_does_not_open_a_running_analysis(self, api, no_pipeline, what: str) -> None:
        game_id = api.make_game("ANALYZING")
        resp = self._request(api, game_id, what, **_KNOWN)
        assert resp.status_code == 409 and "ANALYZING" in resp.json()["detail"]


class TestRestartReconciliation:
    def test_work_that_died_with_the_process_is_marked_failed_regression(self, api) -> None:
        """Symptom: BackgroundTasks die with the process: ANALYZING stayed forever."""
        from playreveal.api.transitions import reconcile_interrupted

        analysing = api.make_game("ANALYZING")
        untouched = api.make_game("DONE")
        with api._factory() as session:
            assert reconcile_interrupted(session) == 1
        assert api.game(analysing).status == "FAILED"
        assert "restart" in json.loads(api.game(analysing).analysis_errors)[0]
        assert api.game(untouched).status == "DONE"
