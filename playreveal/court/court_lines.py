"""FIBA court markings as classed polylines (metres; origin and axes as in CourtPoint).

The classes are side-agnostic: which end or side of the court a line belongs to is decided by
the homography it is fitted from, not by the class (#172). Class 0 is the background.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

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

LINE_CLASSES: tuple[str, ...] = (
    "background", "sideline", "baseline", "halfway", "centre_circle", "key", "free_throw_circle", "three_point",
)
# Projects N×2 court metres to (N×2 pixels, N in-front-of-the-camera flags).
Projector = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]

_L, _W = COURT_LENGTH_M, COURT_WIDTH_M


def _segment(a: tuple[float, float], b: tuple[float, float], step: float) -> np.ndarray:
    n = max(2, int(np.hypot(b[0] - a[0], b[1] - a[1]) / step) + 1)
    t = np.linspace(0.0, 1.0, n)[:, None]
    return np.asarray(a, float) * (1 - t) + np.asarray(b, float) * t


def _arc(centre: tuple[float, float], radius: float, a0: float, a1: float, step: float) -> np.ndarray:
    n = max(3, int(abs(a1 - a0) * radius / step) + 1)
    t = np.linspace(a0, a1, n)
    return np.column_stack([centre[0] + radius * np.cos(t), centre[1] + radius * np.sin(t)])


def _one_end(step: float) -> list[tuple[int, np.ndarray]]:
    """Key, free-throw circle (solid half) and three-point line of the left end (x = 0)."""
    mid = _W / 2
    low, high = mid - KEY_WIDTH_M / 2, mid + KEY_WIDTH_M / 2
    arc_angle = float(np.arcsin((mid - THREE_POINT_CORNER_M) / THREE_POINT_RADIUS_M))
    corner_end = HOOP_CENTRE_M + THREE_POINT_RADIUS_M * np.cos(arc_angle)
    return [
        (5, _segment((0, low), (FREE_THROW_LINE_M, low), step)),
        (5, _segment((0, high), (FREE_THROW_LINE_M, high), step)),
        (5, _segment((FREE_THROW_LINE_M, low), (FREE_THROW_LINE_M, high), step)),
        (6, _arc((FREE_THROW_LINE_M, mid), CENTRE_CIRCLE_RADIUS_M, -np.pi / 2, np.pi / 2, step)),
        (7, _segment((0, THREE_POINT_CORNER_M), (corner_end, THREE_POINT_CORNER_M), step)),
        (7, _segment((0, _W - THREE_POINT_CORNER_M), (corner_end, _W - THREE_POINT_CORNER_M), step)),
        (7, _arc((HOOP_CENTRE_M, mid), THREE_POINT_RADIUS_M, -arc_angle, arc_angle, step)),
    ]


def line_polylines(step: float) -> list[tuple[int, np.ndarray]]:
    """Every marking as (class id, N×2 points in metres sampled every `step` metres)."""
    lines = [
        (1, _segment((0, 0), (_L, 0), step)),
        (1, _segment((0, _W), (_L, _W), step)),
        (2, _segment((0, 0), (0, _W), step)),
        (2, _segment((_L, 0), (_L, _W), step)),
        (3, _segment((_L / 2, 0), (_L / 2, _W), step)),
        (4, _arc((_L / 2, _W / 2), CENTRE_CIRCLE_RADIUS_M, 0.0, 2 * np.pi, step)),
    ]
    for cls, points in _one_end(step):
        lines += [(cls, points), (cls, np.c_[_L - points[:, 0], points[:, 1]])]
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


def draw_line_classes(labels: np.ndarray, project: Projector, thickness: int, step: float = 0.02) -> np.ndarray:
    """Draw every marking into a class-id image (in place, returned). Lines behind the camera or
    far outside the image are cut, so a wide-angle projection does not draw wrapped-around strokes."""
    import cv2  # noqa: PLC0415 (lazy)

    h, w = labels.shape[:2]
    for cls, line in line_polylines(step):
        px, front = project(line)
        ok = front & (np.abs(px[:, 0] - w / 2) < 1.5 * w) & (np.abs(px[:, 1] - h / 2) < 1.5 * h)
        runs = np.split(np.arange(len(line)), np.flatnonzero(np.diff(ok.astype(int))) + 1)
        for run in runs:
            if len(run) >= 2 and ok[run[0]]:
                pts = np.round(px[run] * 8).astype(np.int32)  # 3 fractional bits
                cv2.polylines(labels, [pts], False, int(cls), thickness, cv2.LINE_8, shift=3)
    return labels


def homography_projector(court_to_image: np.ndarray) -> Projector:
    """Projector of a plane homography (court metres -> image pixels)."""

    def project(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q = np.c_[points, np.ones(len(points))] @ np.asarray(court_to_image, float).T
        return q[:, :2] / q[:, 2:3], q[:, 2] > 0

    return project


def render_line_classes(court_to_image: np.ndarray, shape: tuple[int, int], thickness: int) -> np.ndarray:
    """Class-id image of the markings seen through a court -> image homography."""
    labels = np.zeros(shape, np.uint8)
    return draw_line_classes(labels, homography_projector(court_to_image), thickness)
