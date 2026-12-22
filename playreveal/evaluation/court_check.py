"""Which annotated court nodes disagree with the others of their keyframe (pure, no CVAT).

A misplaced node (a landmark mistaken for another, a click far from its point) shows up as a
node whose pixel is far from where the homography of the remaining nodes puts it. A
leave-one-out test is unreliable with few nodes (a well placed node far from the rest cannot
be predicted by them), so the fit uses every node and drops the worst one while it exceeds the
threshold; the deviation reported is measured against the fit of the nodes that stay. Nodes with
no four well spread (e.g. most of them on the half-court line) define no homography: nothing is
checked then.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from playreveal.config import CourtTrackingConfig
from playreveal.court.auto_anchor import has_well_spread_quad
from playreveal.court.landmarks import LANDMARKS_BY_ID
from playreveal.evaluation.court_draft import MIN_PLACED_POINTS, fit_homography, project

MIN_CHECKED_NODES = MIN_PLACED_POINTS + 1  # with exactly 4 the fit is exact: nothing to compare


def deviating_landmarks(
    placed: Mapping[str, tuple[float, float]], *, threshold_px: float,
    min_triangle_m2: float = CourtTrackingConfig().anchor_min_triangle_m2,
) -> list[tuple[str, float]]:
    """(landmark id, deviation in px) of every node off its predicted position, worst first."""
    names = [k for k in placed if k in LANDMARKS_BY_ID]
    if len(names) < MIN_CHECKED_NODES:
        return []
    court = np.array([[LANDMARKS_BY_ID[k].x_m, LANDMARKS_BY_ID[k].y_m] for k in names], dtype=np.float64)
    pixels = np.array([placed[k] for k in names], dtype=np.float64)
    keep = list(range(len(names)))
    dropped: list[int] = []
    while len(keep) >= MIN_CHECKED_NODES:
        if not has_well_spread_quad(court[keep], min_triangle_m2):
            return []  # collinear nodes leave the fit free along their line: its residuals mean nothing
        matrix = fit_homography(court[keep], pixels[keep])
        if matrix is None:
            return []
        residual = np.linalg.norm(project(matrix, court[keep]) - pixels[keep], axis=1)
        worst = int(residual.argmax())
        if residual[worst] <= threshold_px:
            break
        dropped.append(keep.pop(worst))
    matrix = fit_homography(court[keep], pixels[keep]) if dropped else None
    if matrix is None:
        return []
    deviation = np.linalg.norm(project(matrix, court[dropped]) - pixels[dropped], axis=1)
    return sorted(((names[i], float(d)) for i, d in zip(dropped, deviation, strict=True)),
                  key=lambda item: -item[1])
