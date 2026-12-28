"""FIBA court markings as classed polylines (metres; origin and axes as in CourtPoint), down the middle of the paint.

The rules measure to an edge of the lines, 5 cm wide: the boundary lines are outside the 28 x 15 m and every
other one inside what it limits. The landmarks (`landmarks.py`) keep the measure of the rules.

The classes are side-agnostic: which end or side of the court a line belongs to is decided by
the homography it is fitted from, not by the class (#172). Class 0 is the background.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from playreveal.court.models import (
    CENTRE_CIRCLE_RADIUS_M,
    FREE_THROW_LINE_M,
    HOOP_CENTRE_M,
    KEY_WIDTH_M,
    LINE_WIDTH_M,
    OFFICIAL_COURT,
    THREE_POINT_CORNER_M,
    THREE_POINT_RADIUS_M,
    CourtSize,
)

LINE_CLASSES: tuple[str, ...] = (
    "background", "sideline", "baseline", "halfway", "centre_circle", "key", "free_throw_circle", "three_point",
)
# Projects N×2 court metres to (N×2 pixels, N in-front-of-the-camera flags).
Projector = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]

_HALF = LINE_WIDTH_M / 2


def segment(a: tuple[float, float], b: tuple[float, float], step: float) -> np.ndarray:
    """N x 2 points, one every *step* at most, from *a* to *b*."""
    n = max(2, int(np.hypot(b[0] - a[0], b[1] - a[1]) / step) + 1)
    t = np.linspace(0.0, 1.0, n)[:, None]
    return np.asarray(a, float) * (1 - t) + np.asarray(b, float) * t


def arc(centre: tuple[float, float], radius: float, a0: float, a1: float, step: float) -> np.ndarray:
    """The same along a circle, from the angle *a0* to *a1* (radians)."""
    n = max(3, int(abs(a1 - a0) * radius / step) + 1)
    t = np.linspace(a0, a1, n)
    return np.column_stack([centre[0] + radius * np.cos(t), centre[1] + radius * np.sin(t)])


def _one_end(step: float, court: CourtSize) -> list[tuple[int, np.ndarray]]:
    """Key, free-throw circle (solid half) and three-point line of the left end (x = 0)."""
    width, mid = court.width_m, court.width_m / 2
    low, high = mid - KEY_WIDTH_M / 2 + _HALF, mid + KEY_WIDTH_M / 2 - _HALF
    free_throw, corner, radius = FREE_THROW_LINE_M - _HALF, THREE_POINT_CORNER_M + _HALF, THREE_POINT_RADIUS_M - _HALF
    arc_angle = float(np.arcsin(min(1.0, (mid - corner) / radius)))
    corner_end = HOOP_CENTRE_M + radius * np.cos(arc_angle)
    return [
        (5, segment((-_HALF, low), (free_throw, low), step)),
        (5, segment((-_HALF, high), (free_throw, high), step)),
        (5, segment((free_throw, low), (free_throw, high), step)),
        (6, arc((free_throw, mid), CENTRE_CIRCLE_RADIUS_M - _HALF, -np.pi / 2, np.pi / 2, step)),
        (7, segment((-_HALF, corner), (corner_end, corner), step)),
        (7, segment((-_HALF, width - corner), (corner_end, width - corner), step)),
        (7, arc((HOOP_CENTRE_M, mid), radius, -arc_angle, arc_angle, step)),
    ]


def line_polylines(step: float, court: CourtSize = OFFICIAL_COURT) -> list[tuple[int, np.ndarray]]:
    """Every marking of a *court* as (class id, N×2 points in metres sampled every `step` metres)."""
    length, width = court
    left, right, near, far = -_HALF, length + _HALF, -_HALF, width + _HALF
    lines = [
        (1, segment((left, near), (right, near), step)),
        (1, segment((left, far), (right, far), step)),
        (2, segment((left, near), (left, far), step)),
        (2, segment((right, near), (right, far), step)),
        (3, segment((length / 2, near), (length / 2, far), step)),
        (4, arc((length / 2, width / 2), CENTRE_CIRCLE_RADIUS_M - _HALF, 0.0, 2 * np.pi, step)),
    ]
    for cls, points in _one_end(step, court):
        lines += [(cls, points), (cls, np.c_[length - points[:, 0], points[:, 1]])]
    return lines


def line_template(step: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points (N×2 m), unit tangents (N×2) and class ids (N) of all markings."""
    points, tangents, classes = [], [], []
    for cls, line in line_polylines(step):
        tangent = np.gradient(line, axis=0)
        tangents.append(tangent / np.linalg.norm(tangent, axis=1, keepdims=True))
        points.append(line)
        classes.append(np.full(len(line), cls))
    return np.vstack(points), np.vstack(tangents), np.concatenate(classes)


def homography_projector(court_to_image: np.ndarray) -> Projector:
    """Projector of a plane homography (court metres -> image pixels)."""

    def project(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q = np.c_[points, np.ones(len(points))] @ np.asarray(court_to_image, float).T
        return q[:, :2] / q[:, 2:3], q[:, 2] > 0

    return project
