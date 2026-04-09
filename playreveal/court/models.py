"""Court geometry domain models — immutable."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from pydantic import BaseModel

# FIBA standard court: 28 m × 15 m.
# CourtPoint origin: bottom-left corner of the court (x=0, y=0).
COURT_LENGTH_M = 28.0
COURT_WIDTH_M = 15.0


class CourtPoint(BaseModel):
    """A position on the court expressed in metres."""

    model_config = {"frozen": True}

    x_m: float  # 0 → 28 m (length axis)
    y_m: float  # 0 → 15 m (width axis)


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

    def apply(self, pixel_point: tuple[int, int]) -> CourtPoint:
        """Transform a single pixel point to court coordinates."""
        src = np.array([[[float(pixel_point[0]), float(pixel_point[1])]]], dtype=np.float32)
        dst = cv_perspective_transform(src, self.matrix)
        return CourtPoint(x_m=float(dst[0][0][0]), y_m=float(dst[0][0][1]))

    def apply_batch(self, points: list[tuple[int, int]]) -> list[CourtPoint]:
        """Transform multiple pixel points to court coordinates."""
        if not points:
            return []
        src = np.array([[[float(px), float(py)]] for px, py in points], dtype=np.float32)
        dst = cv_perspective_transform(src, self.matrix)
        return [CourtPoint(x_m=float(d[0][0]), y_m=float(d[0][1])) for d in dst]

    def to_dict(self) -> dict[str, list[list[float]]]:
        return {"matrix": self.matrix.tolist()}

    @classmethod
    def from_dict(cls, data: dict[str, list[list[float]]]) -> HomographyMatrix:
        return cls(matrix=np.array(data["matrix"], dtype=np.float64))

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: Path) -> HomographyMatrix:
        return cls.from_dict(json.loads(path.read_text()))


def cv_perspective_transform(src: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Thin wrapper around cv2.perspectiveTransform for testability."""
    import cv2

    return cv2.perspectiveTransform(src, matrix)
