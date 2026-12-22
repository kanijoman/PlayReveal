"""FIBA court landmarks: named points with known court coordinates (metres).

Single source of truth for calibration references and for the court keypoints
of the evaluation bench. Origin and axes as in CourtPoint: bottom-left corner,
x along the 28 m length, y along the 15 m width.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from playreveal.court.models import (
    CENTRE_CIRCLE_RADIUS_M,
    COURT_LENGTH_M,
    COURT_WIDTH_M,
    FREE_THROW_LINE_M,
    HOOP_CENTRE_M,
    KEY_WIDTH_M,
    THREE_POINT_CORNER_M,
    THREE_POINT_RADIUS_M,
)

_MID_X = COURT_LENGTH_M / 2
_MID_Y = COURT_WIDTH_M / 2
_KEY_LOW = _MID_Y - KEY_WIDTH_M / 2
_KEY_HIGH = _MID_Y + KEY_WIDTH_M / 2
_ARC_TOP = HOOP_CENTRE_M + THREE_POINT_RADIUS_M


@dataclass(frozen=True)
class CourtLandmark:
    id: str
    x_m: float
    y_m: float


COURT_LANDMARKS: tuple[CourtLandmark, ...] = (
    # Corners
    CourtLandmark("c_bl", 0.0, 0.0),
    CourtLandmark("c_br", COURT_LENGTH_M, 0.0),
    CourtLandmark("c_tr", COURT_LENGTH_M, COURT_WIDTH_M),
    CourtLandmark("c_tl", 0.0, COURT_WIDTH_M),
    # Midcourt line and centre circle
    CourtLandmark("m_bl", _MID_X, 0.0),
    CourtLandmark("m_br", _MID_X, COURT_WIDTH_M),
    CourtLandmark("m_c", _MID_X, _MID_Y),
    CourtLandmark("cc_b", _MID_X, _MID_Y - CENTRE_CIRCLE_RADIUS_M),
    CourtLandmark("cc_t", _MID_X, _MID_Y + CENTRE_CIRCLE_RADIUS_M),
    # Elbows (key corners on the free-throw line) and free-throw line centres
    CourtLandmark("ft_l_b", FREE_THROW_LINE_M, _KEY_LOW),
    CourtLandmark("ft_l_t", FREE_THROW_LINE_M, _KEY_HIGH),
    CourtLandmark("ft_r_b", COURT_LENGTH_M - FREE_THROW_LINE_M, _KEY_LOW),
    CourtLandmark("ft_r_t", COURT_LENGTH_M - FREE_THROW_LINE_M, _KEY_HIGH),
    CourtLandmark("ft_l_c", FREE_THROW_LINE_M, _MID_Y),
    CourtLandmark("ft_r_c", COURT_LENGTH_M - FREE_THROW_LINE_M, _MID_Y),
    # Key corners on the baseline
    CourtLandmark("ln_l_bb", 0.0, _KEY_LOW),
    CourtLandmark("ln_l_bt", 0.0, _KEY_HIGH),
    CourtLandmark("ln_r_bb", COURT_LENGTH_M, _KEY_LOW),
    CourtLandmark("ln_r_bt", COURT_LENGTH_M, _KEY_HIGH),
    # Three-point line: corner lines on the baseline and top of the arc
    CourtLandmark("3p_l_b", 0.0, THREE_POINT_CORNER_M),
    CourtLandmark("3p_l_t", 0.0, COURT_WIDTH_M - THREE_POINT_CORNER_M),
    CourtLandmark("3p_r_b", COURT_LENGTH_M, THREE_POINT_CORNER_M),
    CourtLandmark("3p_r_t", COURT_LENGTH_M, COURT_WIDTH_M - THREE_POINT_CORNER_M),
    CourtLandmark("3p_l_c", _ARC_TOP, _MID_Y),
    CourtLandmark("3p_r_c", COURT_LENGTH_M - _ARC_TOP, _MID_Y),
)

LANDMARKS_BY_ID: Mapping[str, CourtLandmark] = MappingProxyType(
    {lm.id: lm for lm in COURT_LANDMARKS}
)
