"""The analysis reports its step as a key, and the web translates it (#124).

The pipeline wrote Spanish ("Cargando vídeo") and the API English ("Starting pipeline"), so the web
in English showed steps in Spanish and the other way round.
"""

from __future__ import annotations

import ast
from pathlib import Path
from unittest.mock import patch

import pytest

from playreveal.config import Phase1Config
from playreveal.pipeline.phase1 import Phase1Result
from playreveal.pipeline.steps import AnalysisStep

pytestmark = pytest.mark.unit

_PHASE1 = Path(__file__).resolve().parents[2] / "playreveal" / "pipeline" / "phase1.py"


class TestStepsAreKeys:
    def test_starting_an_analysis_stores_the_step_key_regression(self, api) -> None:
        """Symptom: the first step was the English text 'Starting pipeline'."""
        game_id = api.make_game("READY")
        with patch("playreveal.api.routers.analysis._run_pipeline_task"):
            api.request("POST", f"/games/{game_id}/analysis/start")
        assert api.game(game_id).analysis_current_step == AnalysisStep.STARTING.value

    def test_a_step_is_stored_as_soon_as_it_begins_regression(self, api, tmp_path: Path) -> None:
        """#20. Symptom: only every five points were stored, so the minute it takes to find the court of a
        match, the first 10 % of the analysis, was shown as «starting»."""
        from playreveal.api.routers.analysis import _run_pipeline_task

        game_id, stored = api.make_game("ANALYZING"), []

        def run(_self, _path, homography_matrix=None, progress_cb=None, output_dir=None) -> Phase1Result:
            for pct, step in ((0.0, AnalysisStep.LOADING_VIDEO), (2.0, AnalysisStep.CALIBRATING),
                              (3.0, AnalysisStep.CALIBRATING), (7.5, AnalysisStep.CALIBRATING)):
                progress_cb(pct, step)
                stored.append((api.game(game_id).analysis_progress_pct, api.game(game_id).analysis_current_step))
            return Phase1Result(success=False, errors=["enough"])

        with patch("playreveal.pipeline.phase1.Phase1Pipeline.run", run):
            _run_pipeline_task(game_id, Phase1Config(output_dir=tmp_path))
        assert stored == [(0.0, "loading_video"), (2.0, "calibrating"), (2.0, "calibrating"), (7.5, "calibrating")]

    def test_the_pipeline_reports_only_step_keys_regression(self) -> None:
        """Symptom: phase1.py passed Spanish literals to the progress callback."""
        calls = [
            node for node in ast.walk(ast.parse(_PHASE1.read_text(encoding="utf-8")))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_cb"
        ]
        assert calls, "the pipeline no longer reports progress"
        for call in calls:
            step = call.args[1]
            assert isinstance(step, ast.Attribute) and isinstance(step.value, ast.Name), ast.dump(step)
            assert step.value.id == "AnalysisStep" and step.attr in AnalysisStep.__members__

    def test_the_keys_are_snake_case_words_the_web_can_look_up(self) -> None:
        assert all(step.value == step.name.lower() for step in AnalysisStep)
