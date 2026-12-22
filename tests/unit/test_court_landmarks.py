"""Unit tests for the FIBA court landmark template (playreveal/court/landmarks.py)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from playreveal.court.landmarks import COURT_LANDMARKS, LANDMARKS_BY_ID
from playreveal.court.models import COURT_LENGTH_M, COURT_WIDTH_M

pytestmark = pytest.mark.unit

# FIBA: key 4.90 m wide centred on the 15 m width, free-throw line 5.80 m from
# the baseline, hoop centre 1.575 m from the baseline, 3-pt radius 6.75 m with
# corner lines 0.90 m from the sidelines, centre circle radius 1.80 m.
_PAINT_LOW = (COURT_WIDTH_M - 4.90) / 2
_PAINT_HIGH = COURT_WIDTH_M - _PAINT_LOW


@pytest.mark.parametrize(
    ("landmark_id", "x_m", "y_m"),
    [
        ("c_bl", 0.0, 0.0),
        ("c_tr", COURT_LENGTH_M, COURT_WIDTH_M),
        ("m_c", 14.0, 7.5),
        ("ft_l_b", 5.8, _PAINT_LOW),
        ("ft_l_t", 5.8, _PAINT_HIGH),
        ("ft_r_b", 22.2, _PAINT_LOW),
        ("ln_l_bb", 0.0, _PAINT_LOW),
        ("ln_r_bt", COURT_LENGTH_M, _PAINT_HIGH),
        ("ft_l_c", 5.8, 7.5),
        ("3p_l_b", 0.0, 0.9),
        ("3p_r_t", COURT_LENGTH_M, 14.1),
        ("3p_l_c", 1.575 + 6.75, 7.5),
        ("3p_r_c", COURT_LENGTH_M - 1.575 - 6.75, 7.5),
        ("cc_b", 14.0, 7.5 - 1.8),
        ("cc_t", 14.0, 7.5 + 1.8),
    ],
)
def test_landmark_matches_fiba_geometry(landmark_id: str, x_m: float, y_m: float) -> None:
    landmark = LANDMARKS_BY_ID[landmark_id]
    assert landmark.x_m == pytest.approx(x_m)
    assert landmark.y_m == pytest.approx(y_m)


def test_landmark_ids_are_unique_and_inside_the_court() -> None:
    ids = [lm.id for lm in COURT_LANDMARKS]
    assert len(ids) == len(set(ids)) == len(LANDMARKS_BY_ID)
    for lm in COURT_LANDMARKS:
        assert 0.0 <= lm.x_m <= COURT_LENGTH_M
        assert 0.0 <= lm.y_m <= COURT_WIDTH_M


class TestWebReferencePointsRegression:
    """Regression #65: the web calibration template put the key at y = 3/12 m.

    Symptom: CourtPointPicker placed the elbows and baseline key corners 9 m apart
    instead of the FIBA 4.90 m, so any homography calibrated with them was skewed.
    Fix: the web points use the FIBA values, and this test keeps every web point
    equal to the Python template (single source of the geometry).
    """

    _TSX = Path(__file__).resolve().parents[2] / "frontend/src/court/referencePoints.ts"
    _POINT = re.compile(r"id:\s*'([^']+)'.*?x_m:\s*([\d.]+),\s*y_m:\s*([\d.]+)")

    def _web(self) -> dict[str, tuple[float, float]]:
        return {m[1]: (float(m[2]), float(m[3])) for m in self._POINT.finditer(self._TSX.read_text(encoding="utf-8"))}

    def test_the_web_offers_every_landmark(self) -> None:
        """#183: the bench's court annotation page places any of them (the centre circle, the arc tops)."""
        assert set(self._web()) == set(LANDMARKS_BY_ID)

    def test_web_points_match_the_python_template(self) -> None:
        web = self._web()
        assert len(web) >= 18
        for lid, (x_m, y_m) in web.items():
            assert lid in LANDMARKS_BY_ID, lid
            assert (x_m, y_m) == pytest.approx(
                (LANDMARKS_BY_ID[lid].x_m, LANDMARKS_BY_ID[lid].y_m)
            ), lid
