"""Court geometry domain models — immutable."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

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


class CourtPoint(BaseModel):
    """A position on the court expressed in metres."""

    model_config = {"frozen": True}

    x_m: float  # 0 → 28 m (length axis)
    y_m: float  # 0 → 15 m (width axis)

    def is_in_court(self, margin_m: float = 0.0) -> bool:
        """Whether it is on the court (the lines are part of it) or at most *margin_m* outside."""
        return (-margin_m <= self.x_m <= COURT_LENGTH_M + margin_m
                and -margin_m <= self.y_m <= COURT_WIDTH_M + margin_m)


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

    def apply(self, pixel_point: tuple[float, float]) -> CourtPoint:
        """Transform a single pixel point (sub-pixel precision) to court coordinates."""
        return self.apply_batch([pixel_point])[0]

    def apply_batch(self, points: Sequence[tuple[float, float]]) -> list[CourtPoint]:
        """Transform multiple pixel points to court coordinates in one float64 call."""
        if not points:
            return []
        src = np.array([[[float(px), float(py)]] for px, py in points], dtype=np.float64)
        dst = cv_perspective_transform(src, self.matrix)
        return [CourtPoint(x_m=float(d[0][0]), y_m=float(d[0][1])) for d in dst]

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


def cv_perspective_transform(src: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Thin wrapper around cv2.perspectiveTransform for testability."""
    import cv2

    return cv2.perspectiveTransform(src, matrix)
