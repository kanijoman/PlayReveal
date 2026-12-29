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



class TestAnalysisReportFailure:
    def test_a_failure_saving_the_quality_report_leaves_the_game_failed_regression(self, api) -> None:
        """Symptom: the pipeline succeeded but quality_report.json could not be written; the exception
        escaped the guarded block and the game stayed ANALYZING until the next restart."""
        game_id = api.make_game("UPLOADED")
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
