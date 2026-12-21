"""The analysis reports its step as a key, and the web translates it (#124).

The pipeline wrote Spanish ("Cargando vídeo") and the API English ("Starting pipeline"), so the web
in English showed steps in Spanish and the other way round.
"""

from __future__ import annotations

import ast
from pathlib import Path
from unittest.mock import patch

import pytest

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
