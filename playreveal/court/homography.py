"""Homography estimator: computes the pixel → court transformation matrix.

Single responsibility: estimate and persist the homography from control points.
Uses RANSAC for robustness against outlier clicks.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from playreveal.court.models import ControlPoint, HomographyMatrix

_MIN_CONTROL_POINTS = 4


class InsufficientControlPointsError(ValueError):
    """Raised when fewer than 4 control points are provided."""


class CourtHomographyEstimator:
    """Estimates a homography from a list of pixel ↔ court correspondences."""

    def __init__(self, control_points: list[ControlPoint]) -> None:
        self._control_points = control_points

    @property
    def control_points(self) -> list[ControlPoint]:
        return self._control_points

    def estimate(self) -> HomographyMatrix:
        """Compute homography via RANSAC. Raises if fewer than 4 points."""
        if len(self._control_points) < _MIN_CONTROL_POINTS:
            raise InsufficientControlPointsError(
                f"Need at least {_MIN_CONTROL_POINTS} control points "
                f"(got {len(self._control_points)})"
            )
        src = np.array(
            [[cp.pixel_x, cp.pixel_y] for cp in self._control_points],
            dtype=np.float32,
        )
        dst = np.array(
            [[cp.court.x_m, cp.court.y_m] for cp in self._control_points],
            dtype=np.float32,
        )
        import cv2  # noqa: PLC0415 (lazy)

        matrix, _ = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if matrix is None:
            raise ValueError("cv2.findHomography returned None — control points may be collinear")
        return HomographyMatrix(matrix=matrix.astype(np.float64))

    def save(self, path: Path) -> None:
        """Persist control points and computed homography to JSON."""
        data = {
            "control_points": [cp.model_dump() for cp in self._control_points],
            "homography": self.estimate().to_dict(),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> CourtHomographyEstimator:
        """Load from a JSON file previously saved by save()."""
        data = json.loads(path.read_text(encoding="utf-8"))
        points = [ControlPoint.model_validate(cp) for cp in data["control_points"]]
        return cls(points)
