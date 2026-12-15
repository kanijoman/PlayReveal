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


_RANK_TOLERANCE = 1e-6  # relative to the largest singular value of the (normalised) DLT system


def _normalise(xy: np.ndarray) -> np.ndarray | None:
    """Hartley normalisation: centroid at the origin, mean distance sqrt(2)."""
    centred = xy - xy.mean(axis=0)
    scale = np.linalg.norm(centred, axis=1).mean()
    return None if scale == 0 else centred * (np.sqrt(2) / scale)


def _determines_homography(court: np.ndarray, pixels: np.ndarray) -> bool:
    """True when the correspondences fix a unique homography (DLT system of rank 8).

    Fails for fewer than 4 points, for all of them on one line, and for 4 points with 3 on a
    line; it holds for more points as long as 4 of them are in general position.
    """
    src, dst = _normalise(court), _normalise(pixels)
    if src is None or dst is None:
        return False
    rows = []
    for (x, y), (u, v) in zip(src, dst, strict=True):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
    singular = np.linalg.svd(np.array(rows), compute_uv=False)
    return bool(len(singular) >= 8 and singular[7] > _RANK_TOLERANCE * singular[0])


def fit_homography(court: np.ndarray, pixels: np.ndarray) -> np.ndarray | None:
    """Court metres -> pixels homography (least squares on exact float pixels, no RANSAC).

    None when the correspondences do not determine a unique homography (see above).
    """
    import cv2

    if len(court) < MIN_PLACED_POINTS or not _determines_homography(court, pixels):
        return None
    matrix, _ = cv2.findHomography(court, pixels, 0)
    return None if matrix is None else np.asarray(matrix, dtype=np.float64)


def project(matrix: np.ndarray, court: np.ndarray) -> np.ndarray:
    """Pixels of court points (N x 2) through a court -> pixels homography."""
    import cv2

    return cv2.perspectiveTransform(np.asarray(court, dtype=np.float64)[:, None, :], matrix)[:, 0, :]


def complete_court_points(
    placed: Mapping[str, tuple[float, float]], *, width: int, height: int
) -> dict[str, tuple[float, float]]:
    """Pixel position of every landmark not in *placed* that falls inside the image.

    *placed* maps landmark ids to pixels. Raises InsufficientControlPointsError with fewer
    than 4 known landmarks or when they do not determine a unique homography (e.g. 3 on a line).
    With more than 4 points the homography is the least-squares fit (a draft: the annotator
    corrects what is off).
    """
    known = [(LANDMARKS_BY_ID[k], uv) for k, uv in placed.items() if k in LANDMARKS_BY_ID]
    if len(known) < MIN_PLACED_POINTS:
        raise InsufficientControlPointsError(f"need at least {MIN_PLACED_POINTS} landmarks (got {len(known)})")
    matrix = fit_homography(np.array([[lm.x_m, lm.y_m] for lm, _ in known], dtype=np.float64),
                            np.array([uv for _, uv in known], dtype=np.float64))
    if matrix is None:
        raise InsufficientControlPointsError("the placed landmarks do not determine a homography (too many on one line)")
    rest = [lm for lm in COURT_LANDMARKS if lm.id not in placed]
    if not rest:
        return {}
    projected = project(matrix, np.array([[lm.x_m, lm.y_m] for lm in rest]))
    return {lm.id: (float(u), float(v)) for lm, (u, v) in zip(rest, projected, strict=True)
            if 0 <= u < width and 0 <= v < height}
