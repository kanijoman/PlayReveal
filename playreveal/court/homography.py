"""Homography estimator: computes the pixel → court transformation matrix.

Single responsibility: estimate, check and persist the homography from control points.

RANSAC finds the clicks that disagree with the rest (mis-clicks, flagged as outliers). The fit is
validated by leaving each point out in turn and predicting it from the others: four points always
fit exactly, so an error measured on the points of the fit is zero whatever the clicks (#123).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

from playreveal.config import CalibrationConfig
from playreveal.court.models import ControlPoint, HomographyMatrix

_MIN_CONTROL_POINTS = 4
# Leaving one point out must still leave a fit of four: five points are needed to verify anything.
_MIN_VERIFIABLE_POINTS = 5


def has_well_spread_quad(court: np.ndarray, min_triangle_m2: float) -> bool:
    """True when four of the court points have no three on (or near) a line.

    Four points with three on a line still give a homography, free along that line. Repeated points are
    checked once.
    """
    distinct = np.unique(np.round(np.asarray(court, float), 3), axis=0)
    return any(
        all(_triangle_m2(*triple) >= min_triangle_m2 for triple in combinations(quad, 3))
        for quad in combinations(distinct, 4)
    )


def _triangle_m2(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    return float(abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) / 2)


class InsufficientControlPointsError(ValueError):
    """Raised when fewer than 4 control points are provided."""


@dataclass(frozen=True)
class CalibrationFit:
    """The homography of a set of clicks and how far it can be trusted."""

    matrix: HomographyMatrix
    # RANSAC: False marks a click that disagrees with the rest (a mis-click), in the order given.
    inliers: tuple[bool, ...]
    # Worst error (m) predicted for a point left out of the fit; None when fewer than five points.
    max_error_m: float | None
    validated: bool


class CourtHomographyEstimator:
    """Estimates a homography from a list of pixel ↔ court correspondences."""

    def __init__(
        self, control_points: list[ControlPoint], calibration: CalibrationConfig | None = None
    ) -> None:
        self._control_points = control_points
        self._calibration = calibration or CalibrationConfig()

    @property
    def control_points(self) -> list[ControlPoint]:
        return self._control_points

    def estimate(self) -> HomographyMatrix:
        """The homography of the points (see fit). Raises if fewer than 4 points."""
        return self.fit().matrix

    def fit(self) -> CalibrationFit:
        """Homography, RANSAC outliers and leave-one-out validation. Raises if fewer than 4 points."""
        if len(self._control_points) < _MIN_CONTROL_POINTS:
            raise InsufficientControlPointsError(
                f"Need at least {_MIN_CONTROL_POINTS} control points "
                f"(got {len(self._control_points)})"
            )
        src, dst = _correspondences(self._control_points)
        matrix, inliers = _ransac(src, dst, self._calibration.ransac_threshold_m)
        max_error = self._max_leave_one_out_error(src, dst)
        validated = max_error is not None and max_error <= self._calibration.max_leave_one_out_error_m
        return CalibrationFit(
            matrix=HomographyMatrix(matrix=matrix),
            inliers=tuple(bool(v) for v in inliers),
            max_error_m=max_error,
            validated=validated,
        )

    def _max_leave_one_out_error(self, src: np.ndarray, dst: np.ndarray) -> float | None:
        """Each point predicted from the fit of the others; the worst of them, in metres."""
        n = len(src)
        if n < _MIN_VERIFIABLE_POINTS:
            return None
        worst = 0.0
        for i in range(n):
            keep = np.arange(n) != i
            try:
                matrix, _ = _ransac(src[keep], dst[keep], self._calibration.ransac_threshold_m)
            except ValueError:
                # The subset does not determine a homography (collinear points): not verifiable,
                # but the fit of all the points stands.
                return None
            predicted = _project(matrix, src[i])
            worst = max(worst, float(np.linalg.norm(predicted - dst[i])))
        return worst

    def save(self, path: Path) -> None:
        """Persist control points and computed homography to JSON."""
        data = {
            "control_points": [cp.model_dump() for cp in self._control_points],
            "homography": self.estimate().to_dict(),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path, calibration: CalibrationConfig | None = None) -> CourtHomographyEstimator:
        """Load from a JSON file previously saved by save()."""
        data = json.loads(path.read_text(encoding="utf-8"))
        points = [ControlPoint.model_validate(cp) for cp in data["control_points"]]
        return cls(points, calibration)


def _correspondences(control_points: list[ControlPoint]) -> tuple[np.ndarray, np.ndarray]:
    src = np.array([[cp.pixel_x, cp.pixel_y] for cp in control_points], dtype=np.float64)
    dst = np.array([[cp.court.x_m, cp.court.y_m] for cp in control_points], dtype=np.float64)
    return src, dst


def _ransac(src: np.ndarray, dst: np.ndarray, threshold_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Homography and its inlier mask. The threshold is in court metres (the destination space)."""
    import cv2  # noqa: PLC0415 (lazy)

    matrix, mask = cv2.findHomography(src, dst, cv2.RANSAC, threshold_m)
    if matrix is None:
        raise ValueError("cv2.findHomography returned None — control points may be collinear")
    inliers = np.ones(len(src), dtype=bool) if mask is None else mask.reshape(-1).astype(bool)
    return matrix.astype(np.float64), inliers


def _project(matrix: np.ndarray, pixel: np.ndarray) -> np.ndarray:
    """Court metres (x, y) of a pixel under the homography."""
    x, y, w = matrix @ np.array([pixel[0], pixel[1], 1.0])
    return np.array([x / w, y / w])
