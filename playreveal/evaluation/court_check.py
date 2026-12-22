"""Which annotated court nodes disagree with the others of their frame (pure, no CVAT).

A misplaced node (a landmark mistaken for another, a click on another sport's line) is one the
court of the other nodes does not explain. A least-squares fit of every node hides it: the error
spreads over all of them, and a node moved along its own line (the half-court line crossing the
volleyball touchline instead of the basketball one) leaves no residual above a few pixels. So the
check looks for consensus: every well-spread set of 4 nodes fixes a court exactly, the one that
explains the most nodes within the threshold wins, and the nodes it leaves out are measured against
the least-squares court of the agreeing ones. At least `MIN_CONSENSUS` nodes must agree: with one
node off among 5, any 4 fit exactly and the wrong one cannot be told apart. Nodes with no four well
spread (most of them on the half-court line) fix no court: nothing is checked then.
"""

from __future__ import annotations

from collections.abc import Mapping
from itertools import combinations, islice

import numpy as np

from playreveal.config import CourtTrackingConfig
from playreveal.court.auto_anchor import has_well_spread_quad
from playreveal.court.landmarks import LANDMARKS_BY_ID
from playreveal.evaluation.court_draft import MIN_PLACED_POINTS, fit_homography, project

MIN_CHECKED_NODES = MIN_PLACED_POINTS + 1  # with exactly 4 the fit is exact: nothing to compare
MIN_CONSENSUS = MIN_PLACED_POINTS + 1  # agreeing nodes needed to call the others wrong
_MAX_QUADS = 3000  # 25 nodes give 12 650 sets of 4: an even sample of them is plenty


def _quads(n: int) -> list[tuple[int, ...]]:
    """Sets of 4 node indices, all of them or an evenly spread, deterministic sample."""
    total = n * (n - 1) * (n - 2) * (n - 3) // 24
    stride = max(1, -(-total // _MAX_QUADS))
    return list(islice(combinations(range(n), 4), 0, None, stride))


def _consensus(court: np.ndarray, pixels: np.ndarray, threshold_px: float, min_triangle_m2: float) -> np.ndarray | None:
    """Mask of the largest set of nodes one exactly fitted court explains (ties: the closer fit)."""
    import cv2  # noqa: PLC0415 (lazy)

    best: tuple[int, float] | None = None
    best_mask = None
    for quad in _quads(len(court)):
        idx = list(quad)
        if not has_well_spread_quad(court[idx], min_triangle_m2):
            continue
        matrix = cv2.getPerspectiveTransform(court[idx].astype(np.float32), pixels[idx].astype(np.float32))
        residual = np.linalg.norm(project(matrix, court) - pixels, axis=1)
        mask = residual <= threshold_px
        key = (int(mask.sum()), -float(residual[mask].mean()))
        if best is None or key > best:
            best, best_mask = key, mask
    return best_mask


def _checkable(placed: Mapping[str, tuple[float, float]],
               min_triangle_m2: float) -> tuple[list[str], np.ndarray, np.ndarray] | None:
    """Names (sorted: the order of the nodes does not matter), court metres and pixels of the known
    nodes, when there are enough of them and four well spread; None otherwise."""
    names = sorted(k for k in placed if k in LANDMARKS_BY_ID)
    if len(names) < MIN_CHECKED_NODES:
        return None
    court = np.array([[LANDMARKS_BY_ID[k].x_m, LANDMARKS_BY_ID[k].y_m] for k in names], dtype=np.float64)
    if not has_well_spread_quad(court, min_triangle_m2):
        return None  # collinear nodes leave the court free along their line: residuals mean nothing
    return names, court, np.array([placed[k] for k in names], dtype=np.float64)


def deviating_landmarks(
    placed: Mapping[str, tuple[float, float]], *, threshold_px: float,
    min_triangle_m2: float = CourtTrackingConfig().anchor_min_triangle_m2,
) -> list[tuple[str, float]]:
    """(landmark id, deviation in px) of every node off the court of the others, worst first."""
    checkable = _checkable(placed, min_triangle_m2)
    if checkable is None:
        return []
    names, court, pixels = checkable
    agree = _consensus(court, pixels, threshold_px, min_triangle_m2)
    if agree is None or agree.sum() < MIN_CONSENSUS or agree.all():
        return []
    matrix = fit_homography(court[agree], pixels[agree])
    if matrix is None:
        return []
    deviation = np.linalg.norm(project(matrix, court) - pixels, axis=1)
    found = [(names[i], float(deviation[i])) for i in np.flatnonzero(~agree) if deviation[i] > threshold_px]
    return sorted(found, key=lambda item: -item[1])
