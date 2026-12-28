"""The court of a hall may not measure 28 x 15 m: its size is found with the camera (#191)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from playreveal.camera import calibration
from playreveal.camera.calibration import MatchCamera, calibrate_camera
from playreveal.camera.line_evidence import LineEvidence, line_maps
from playreveal.camera.model import SHARED_UNKNOWNS, VIEW_UNKNOWNS, CameraViews
from playreveal.config import CameraConfig, CourtTrackingConfig
from playreveal.court.models import OFFICIAL_COURT, CourtSize
from tests.unit.camera_scene import (
    SIZE,
    court_error_m,
    features_of,
    line_labels,
    look_at,
    panning_camera,
    scenery,
)

_CFG = CameraConfig(search_cameras=10_000)
_SMALL = CourtSize(27.2, 14.6)  # that of culleredo-gijon-1


def _calibrated(truth: CameraViews) -> MatchCamera:
    return calibrate_camera(features_of(truth, scenery(1)), line_labels(truth), SIZE, None, _CFG, CourtTrackingConfig())


@pytest.mark.parametrize("court", [_SMALL, CourtSize(26.0, 14.0)])
def test_a_smaller_court_is_measured_regression(court: CourtSize) -> None:
    """Symptom: taken for one of 28 x 15 m, the court of a hall was 0.3 m off and nothing said so."""
    truth = panning_camera(17, court=court)
    camera = _calibrated(truth)
    assert tuple(camera.views.court) == pytest.approx(tuple(court), abs=0.15)
    assert camera.score > 0.9 and court_error_m(camera.views, truth.take(camera.members)) < 0.1  # held back to 28 m, one of 26 measures 10 cm more


@pytest.mark.parametrize("lens", [0.0, 0.12])
def test_an_official_court_measures_exactly_what_it_should(lens: float) -> None:
    """Not 28.03 m: what is within the error of measuring it is the official court."""
    assert _calibrated(panning_camera(17, lens=lens)).views.court == OFFICIAL_COURT


@pytest.mark.parametrize("doubt", [
    {"court_sizes_m": ((27.5, 30.0), (12.0, 17.0))},  # no court measures that
    {"other_size_min_score": 1.0},  # too few of its lines are in their place: a wrong court may gain some with another size
], ids=["size", "score"])
def test_another_size_is_only_believed_beyond_doubt(doubt: dict[str, object]) -> None:
    cfg = _CFG.model_copy(update=doubt)
    truth = panning_camera(17, court=_SMALL)
    camera = calibrate_camera(features_of(truth, scenery(1)), line_labels(truth), SIZE, None, cfg, CourtTrackingConfig())
    assert camera.views.court == OFFICIAL_COURT


def test_with_one_end_in_view_the_court_is_the_official_one() -> None:
    """Nothing says how long it is."""
    seen = panning_camera(12)
    left = np.stack([look_at(tuple(seen.position), (3.0 + 0.3 * i, 6.5, 0.5)) for i in range(12)])
    camera = _calibrated(CameraViews(left, seen.focals * 1.3, seen.position, 0.0, SIZE))
    assert camera.views.court == OFFICIAL_COURT


def test_a_court_put_in_a_wrong_place_goes_to_the_better_one_that_the_free_size_finds_regression(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The search left it metres away and the official fit stuck there. The free one got out, but measuring as an official
    court it was thrown away, and the court in the wrong place taken for good (#215)."""
    truth = panning_camera(9)
    aside = replace(truth, position=truth.position + (4.0, -3.0, 0.0))
    monkeypatch.setattr(calibration, "find_court", lambda found, *_: aside.take(found.members))
    camera = calibrate_camera(features_of(truth, scenery(1)), line_labels(truth), SIZE, None,
                              _CFG.model_copy(update={"min_score": 0.1}), CourtTrackingConfig())
    assert camera.views.court == OFFICIAL_COURT
    assert camera.score > 0.9 and court_error_m(camera.views, truth.take(camera.members)) < 0.06


def test_the_views_of_a_camera_keep_the_size_of_its_court() -> None:
    views = panning_camera(3, court=_SMALL)
    step = np.zeros(VIEW_UNKNOWNS * 3 + SHARED_UNKNOWNS)
    step[-2:] = 0.1, -0.2
    assert views.take([1]).court == _SMALL and tuple(views.moved(step).court) == pytest.approx((27.3, 14.4))


def test_the_slope_of_the_lines_by_the_size_of_the_court_is_the_measured_one() -> None:
    truth = panning_camera(9, court=_SMALL)
    evidence, count = LineEvidence(line_maps(line_labels(truth), SIZE, None), 24.0, _CFG), VIEW_UNKNOWNS * 9 + SHARED_UNKNOWNS
    step = np.zeros(count)
    step[-2:] = 0.3, 0.2
    views, size = truth.moved(step), 1e-3
    equations = evidence.equations(views)
    slope = np.bincount(equations.unknowns.ravel(), equations.slope.ravel(), count)[-2:]
    measured = [(evidence.cost(views.moved(e)) - evidence.cost(views.moved(-e))) / (2 * size) for e in np.eye(count)[-2:] * size]
    assert 2 * slope == pytest.approx(np.array(measured), rel=0.15)
