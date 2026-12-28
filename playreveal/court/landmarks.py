"""FIBA court landmarks: named points with known court coordinates (metres).

Single source of truth for calibration references and for the court keypoints
of the evaluation bench. Origin and axes as in CourtPoint: bottom-left corner,
x along the length (28 m), y along the width (15 m).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from playreveal.court.models import (
    CENTRE_CIRCLE_RADIUS_M,
    FREE_THROW_LINE_M,
    HOOP_CENTRE_M,
    KEY_WIDTH_M,
    OFFICIAL_COURT,
    THREE_POINT_CORNER_M,
    THREE_POINT_RADIUS_M,
    CourtSize,
)

_ARC_TOP = HOOP_CENTRE_M + THREE_POINT_RADIUS_M


@dataclass(frozen=True)
class CourtLandmark:
    id: str
    x_m: float
    y_m: float


def landmarks_of(court: CourtSize) -> tuple[CourtLandmark, ...]:
    """The landmarks of a *court* of that size, always in the same order: each end keeps its measures."""
    length, width = court
    mid_x, mid_y = length / 2, width / 2
    key_low, key_high = mid_y - KEY_WIDTH_M / 2, mid_y + KEY_WIDTH_M / 2
    return (
        # Corners
        CourtLandmark("c_bl", 0.0, 0.0),
        CourtLandmark("c_br", length, 0.0),
        CourtLandmark("c_tr", length, width),
        CourtLandmark("c_tl", 0.0, width),
        # Midcourt line and centre circle
        CourtLandmark("m_bl", mid_x, 0.0),
        CourtLandmark("m_br", mid_x, width),
        CourtLandmark("m_c", mid_x, mid_y),
        CourtLandmark("cc_b", mid_x, mid_y - CENTRE_CIRCLE_RADIUS_M),
        CourtLandmark("cc_t", mid_x, mid_y + CENTRE_CIRCLE_RADIUS_M),
        # Elbows (key corners on the free-throw line) and free-throw line centres
        CourtLandmark("ft_l_b", FREE_THROW_LINE_M, key_low),
        CourtLandmark("ft_l_t", FREE_THROW_LINE_M, key_high),
        CourtLandmark("ft_r_b", length - FREE_THROW_LINE_M, key_low),
        CourtLandmark("ft_r_t", length - FREE_THROW_LINE_M, key_high),
        CourtLandmark("ft_l_c", FREE_THROW_LINE_M, mid_y),
        CourtLandmark("ft_r_c", length - FREE_THROW_LINE_M, mid_y),
        # Key corners on the baseline
        CourtLandmark("ln_l_bb", 0.0, key_low),
        CourtLandmark("ln_l_bt", 0.0, key_high),
        CourtLandmark("ln_r_bb", length, key_low),
        CourtLandmark("ln_r_bt", length, key_high),
        # Three-point line: corner lines on the baseline and top of the arc
        CourtLandmark("3p_l_b", 0.0, THREE_POINT_CORNER_M),
        CourtLandmark("3p_l_t", 0.0, width - THREE_POINT_CORNER_M),
        CourtLandmark("3p_r_b", length, THREE_POINT_CORNER_M),
        CourtLandmark("3p_r_t", length, width - THREE_POINT_CORNER_M),
        CourtLandmark("3p_l_c", _ARC_TOP, mid_y),
        CourtLandmark("3p_r_c", length - _ARC_TOP, mid_y),
    )


COURT_LANDMARKS: tuple[CourtLandmark, ...] = landmarks_of(OFFICIAL_COURT)

LANDMARKS_BY_ID: Mapping[str, CourtLandmark] = MappingProxyType(
    {lm.id: lm for lm in COURT_LANDMARKS}
)
