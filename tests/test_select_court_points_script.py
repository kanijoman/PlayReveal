"""scripts/select_court_points.py writes the court references the pipeline can read (#133).

Its six references were not marks of the court (they fell in the paint's margin or in the band) and
its JSON had flat ``court_x_m``/``court_y_m`` keys, while ``CourtHomographyEstimator.load`` expects
``court: {x_m, y_m}``. The pipeline swallowed the error and ran without a homography.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from playreveal.court.homography import CourtHomographyEstimator
from playreveal.court.landmarks import COURT_LANDMARKS

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "select_court_points.py"
_LANDMARKS = {lm.id: lm for lm in COURT_LANDMARKS}

pytestmark = pytest.mark.unit


def _load_script():
    spec = importlib.util.spec_from_file_location("select_court_points_script", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["select_court_points_script"] = module
    spec.loader.exec_module(module)
    return module


def _clicks_for_references(script) -> list[tuple[int, int]]:
    """Pixels of a synthetic camera that sees the court as an affine image of its metres."""
    return [
        (int(100 + lm.x_m * 40), int(500 - lm.y_m * 30))
        for lm in (_LANDMARKS[i] for i in script.REFERENCE_IDS)
    ]


class TestReferencesAreMarksOfTheCourt:
    def test_every_reference_is_a_landmark_of_the_court_regression(self) -> None:
        """Symptom: four of the six references (1.25 m, 0 / 5.80 m …) were not painted on the court."""
        script = _load_script()
        assert len(script.REFERENCE_IDS) == 6
        assert set(script.REFERENCE_IDS) <= set(_LANDMARKS)


class TestTheWrittenFileIsReadableByTheEstimator:
    def test_the_file_round_trips_through_the_homography_estimator_regression(self, tmp_path: Path) -> None:
        """Symptom: the JSON had court_x_m/court_y_m at the top of each point, so
        CourtHomographyEstimator.load failed with 'court Field required' and the analysis ran
        without a homography."""
        script = _load_script()
        out = tmp_path / "points.json"
        script.save_control_points(_clicks_for_references(script), out)

        estimator = CourtHomographyEstimator.load(out)
        estimated = estimator.estimate()

        for cp, lm_id in zip(estimator.control_points, script.REFERENCE_IDS, strict=True):
            assert (cp.court.x_m, cp.court.y_m) == (_LANDMARKS[lm_id].x_m, _LANDMARKS[lm_id].y_m)
            projected = estimated.apply((cp.pixel_x, cp.pixel_y))
            assert abs(projected.x_m - cp.court.x_m) < 0.05
            assert abs(projected.y_m - cp.court.y_m) < 0.05


class TestTheOperatorKnowsWhatToClick:
    def test_every_reference_has_a_description_regression(self) -> None:
        """Symptom (review of #152): the window asked 'Click: c_bl', an id nobody can read."""
        script = _load_script()
        for lm_id in script.REFERENCE_IDS:
            description = script.describe_reference(lm_id)
            assert description != lm_id and "(" in description and "m)" in description
