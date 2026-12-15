"""Draft of the court landmarks from a few the annotator placed (pure, no CVAT).

A person marks 4 recognisable landmarks in a keyframe; the rest of the template is projected
through the homography those points define, so they only drag the nodes that are off.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from playreveal.court.homography import InsufficientControlPointsError
from playreveal.court.landmarks import COURT_LANDMARKS, LANDMARKS_BY_ID

MIN_PLACED_POINTS = 4  # a homography needs 4 non-collinear correspondences


def _collinear(court_xy: np.ndarray) -> bool:
    centred = court_xy - court_xy.mean(axis=0)
    return bool(np.linalg.matrix_rank(centred, tol=1e-6) < 2)


def complete_court_points(
    placed: Mapping[str, tuple[float, float]], *, width: int, height: int
) -> dict[str, tuple[float, float]]:
    """Pixel position of every landmark not in *placed* that falls inside the image.

    *placed* maps landmark ids to pixels. Raises InsufficientControlPointsError with fewer
    than 4 known landmarks or with all of them on one line. With more than 4 points the
    homography is the least-squares fit (a draft: the annotator corrects what is off).
    """
    import cv2

    known = [(LANDMARKS_BY_ID[k], uv) for k, uv in placed.items() if k in LANDMARKS_BY_ID]
    if len(known) < MIN_PLACED_POINTS:
        raise InsufficientControlPointsError(f"need at least {MIN_PLACED_POINTS} landmarks (got {len(known)})")
    court = np.array([[lm.x_m, lm.y_m] for lm, _ in known], dtype=np.float64)
    if _collinear(court):
        raise InsufficientControlPointsError("the placed landmarks lie on one line")
    pixels = np.array([uv for _, uv in known], dtype=np.float64)
    matrix, _ = cv2.findHomography(court, pixels, 0)  # exact float pixels, no RANSAC: it is a draft
    if matrix is None:
        raise InsufficientControlPointsError("the placed landmarks do not define a homography")

    rest = [lm for lm in COURT_LANDMARKS if lm.id not in placed]
    if not rest:
        return {}
    projected = cv2.perspectiveTransform(
        np.array([[[lm.x_m, lm.y_m]] for lm in rest], dtype=np.float64), matrix)[:, 0, :]
    return {lm.id: (float(u), float(v)) for lm, (u, v) in zip(rest, projected, strict=True)
            if 0 <= u < width and 0 <= v < height}
