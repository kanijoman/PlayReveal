"""Court geometry domain models — immutable."""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
from pydantic import BaseModel

# FIBA standard court: 28 m × 15 m.
# CourtPoint origin: bottom-left corner of the court (x=0, y=0).
COURT_LENGTH_M = 28.0
COURT_WIDTH_M = 15.0
# Markings (FIBA Official Basketball Rules, court diagram, 2010 and later).
LINE_WIDTH_M = 0.05  # paint outside the measures of the court (boundary lines) and inside every other one
KEY_WIDTH_M = 4.90
FREE_THROW_LINE_M = 5.80  # from the inner edge of the baseline
HOOP_CENTRE_M = 1.575  # from the inner edge of the baseline
THREE_POINT_RADIUS_M = 6.75
THREE_POINT_CORNER_M = 0.90  # corner lines, from the sidelines
CENTRE_CIRCLE_RADIUS_M = 1.80  # the free-throw circles have the same radius


class CourtSize(NamedTuple):
    """What a court measures. Not every hall has room for the official one (#191): a smaller court keeps the measures of
    its ends (key, hoop, three-point line), and the halfway line in the middle."""

    length_m: float = COURT_LENGTH_M
    width_m: float = COURT_WIDTH_M


OFFICIAL_COURT = CourtSize()


class CourtPoint(BaseModel):
    """A position on the court expressed in metres."""

    model_config = {"frozen": True}

    x_m: float  # 0 → 28 m (length axis), or what the court measures
    y_m: float  # 0 → 15 m (width axis), too


class ControlPoint(BaseModel):
    """A correspondence between a pixel location and a court position."""

    model_config = {"frozen": True}

    pixel_x: int
    pixel_y: int
    court: CourtPoint


class HomographyMatrix(BaseModel):
    """A 3×3 projective homography matrix (pixel → court metres)."""

    model_config = {"frozen": True, "arbitrary_types_allowed": True}

    matrix: np.ndarray  # shape (3, 3), dtype float64

    def apply(self, pixels: np.ndarray) -> np.ndarray:
        """Where on the court (n x 2, m) are those pixels (n x 2, with their decimals)."""
        import cv2  # noqa: PLC0415 (lazy)

        if not len(pixels):
            return np.empty((0, 2))
        return np.asarray(cv2.perspectiveTransform(np.asarray(pixels, np.float64)[:, None], self.matrix)[:, 0])

    def to_dict(self) -> dict[str, list[list[float]]]:
        return {"matrix": self.matrix.tolist()}

    @classmethod
    def from_dict(cls, data: dict[str, list[list[float]]]) -> HomographyMatrix:
        return cls(matrix=np.array(data["matrix"], dtype=np.float64))

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> HomographyMatrix:
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
