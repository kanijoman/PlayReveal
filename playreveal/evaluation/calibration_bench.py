"""Per-frame court calibration on the bench: the propagation baseline of #20.

The bench annotates court landmarks on some frames. Those are the ground truth of the reprojection
metric, and also what a person would click to calibrate: a frame with four or more landmarks is an
*anchor* (its homography is fitted from them, the way the manual flow does), and the court is carried
from it to the rest of its shot by `playreveal.court.propagation`. Anchors are not predicted (their
error would be the fit residual, not the method's): the frames that remain are scored as usual.

Frames are numbered from 1 as in the annotations; ``grays[k - 1]`` is frame *k*, analysed at
`CourtTrackingConfig.analysis_width` (``scale`` is that width over the real one).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from playreveal.config import CourtTrackingConfig
from playreveal.court.landmarks import LANDMARKS_BY_ID
from playreveal.court.propagation import is_shot_cut, propagate
from playreveal.evaluation.court_draft import MIN_PLACED_POINTS, fit_homography
from playreveal.evaluation.metrics import reprojection_scores

Keypoints = Mapping[int, Mapping[str, tuple[float, float]]]


@dataclass(frozen=True)
class ClipCalibration:
    homographies: dict[int, np.ndarray]  # frame -> image -> court, in the pixels of the real video
    anchors: tuple[int, ...]  # frames calibrated by hand (the manual points the method needs)
    cuts: tuple[int, ...]  # first frame of every shot after the first
    uncovered: tuple[int, ...]  # annotated frames with neither an anchor nor a trusted chain


def _triangle_m2(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    return float(abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) / 2)


def _has_well_spread_quad(court: np.ndarray, min_triangle_m2: float) -> bool:
    """True when four of the points have no three on (or near) a line, judged on the court itself."""
    return any(
        all(_triangle_m2(*triple) >= min_triangle_m2 for triple in combinations(quad, 3))
        for quad in combinations(court, 4)
    )


def anchor_matrix(
    points: Mapping[str, tuple[float, float]], cfg: CourtTrackingConfig
) -> np.ndarray | None:
    """Image -> court homography fitted to annotated landmarks; None when they do not pin one down.

    Four points are not enough if three of them are collinear on the court (the key corners and the
    corner three of one baseline): the fit still returns a matrix, free along that line.
    """
    ids = list(points)
    court = np.array([[LANDMARKS_BY_ID[i].x_m, LANDMARKS_BY_ID[i].y_m] for i in ids], dtype=np.float64)
    pixels = np.array([points[i] for i in ids], dtype=np.float64).reshape(-1, 2)
    if len(court) < MIN_PLACED_POINTS or not _has_well_spread_quad(court, cfg.anchor_min_triangle_m2):
        return None
    to_pixels = fit_homography(court, pixels)
    if to_pixels is None:
        return None
    matrix: np.ndarray = np.linalg.inv(to_pixels)
    return np.asarray(matrix / matrix[2, 2], dtype=np.float64)


def find_cuts(grays: Sequence[np.ndarray], cfg: CourtTrackingConfig) -> list[int]:
    """First frame (numbered from 1) of every shot after the first."""
    return [i + 1 for i in range(1, len(grays)) if is_shot_cut(grays[i - 1], grays[i], cfg)]


def _scaled(points: Mapping[str, tuple[float, float]], scale: float) -> dict[str, tuple[float, float]]:
    return {lid: (u * scale, v * scale) for lid, (u, v) in points.items()}


def _walks(pick: int, start: int, end: int, grays: Sequence[np.ndarray]) -> list[list[tuple[int, np.ndarray]]]:
    """Frames to walk from *pick* forward to the end of its shot and back to its start."""
    return [
        [(f, grays[f - 1]) for f in range(pick, end + 1)],
        [(f, grays[f - 1]) for f in range(pick, start - 1, -1)],
    ]


def _cover_shot(
    grays: Sequence[np.ndarray],
    anchorable: Mapping[int, np.ndarray],
    sizes: Mapping[int, int],
    shot: tuple[int, int],
    cfg: CourtTrackingConfig,
) -> tuple[list[int], dict[int, tuple[int, np.ndarray]]]:
    """Anchors needed in a shot and, per frame reached, (distance to its anchor, homography)."""
    start, end = shot
    here = {f: m for f, m in anchorable.items() if start <= f <= end}
    anchors: list[int] = []
    reached: dict[int, tuple[int, np.ndarray]] = {}
    while remaining := [f for f in here if f not in reached]:
        pick = max(remaining, key=lambda f: (sizes[f], -f))  # most landmarks; the earliest on a tie
        anchors.append(pick)
        for walk in _walks(pick, start, end, grays):
            for frame, matrix in propagate(here[pick], walk, cfg).items():
                if frame not in reached or abs(frame - pick) < reached[frame][0]:
                    reached[frame] = (abs(frame - pick), matrix)
    return anchors, reached


def predict_clip(
    grays: Sequence[np.ndarray], keypoints: Keypoints, *, scale: float, cfg: CourtTrackingConfig
) -> ClipCalibration:
    """Calibrate every frame the annotated anchors can reach; the others stay without a homography."""
    anchorable: dict[int, np.ndarray] = {}
    for frame, points in keypoints.items():
        matrix = anchor_matrix(_scaled(points, scale), cfg) if 1 <= frame <= len(grays) else None
        if matrix is not None:
            anchorable[frame] = matrix
    cuts = find_cuts(grays, cfg)
    edges = [1, *cuts, len(grays) + 1]
    anchors: list[int] = []
    reached: dict[int, np.ndarray] = {}
    sizes = {f: len(keypoints[f]) for f in anchorable}
    for start, stop in zip(edges, edges[1:], strict=False):
        shot_anchors, shot_reached = _cover_shot(grays, anchorable, sizes, (start, stop - 1), cfg)
        anchors += shot_anchors
        reached |= {f: m for f, (_, m) in shot_reached.items()}
    to_pixels = np.diag([scale, scale, 1.0])
    homographies = {f: m @ to_pixels for f, m in reached.items() if f not in anchors}
    uncovered = tuple(sorted(f for f in keypoints if f not in homographies and f not in anchors))
    return ClipCalibration(homographies, tuple(sorted(anchors)), tuple(cuts), uncovered)


@dataclass(frozen=True)
class FrameError:
    frame: int
    landmarks: int  # annotated landmarks the error is measured on
    anchor_distance: int | None  # frames to the nearest anchor (how far the chain had to carry the court)
    error_m: float | None  # mean distance (m) over the landmarks; None when the frame has no homography


def frame_errors(keypoints: Keypoints, result: ClipCalibration) -> list[FrameError]:
    """The reprojection error of every annotated frame that is not an anchor, to see drift with distance."""
    rows = []
    for frame in sorted(f for f in keypoints if f not in result.anchors):
        matrix = result.homographies.get(frame)
        scores = reprojection_scores({frame: keypoints[frame]}, {frame: matrix}) if matrix is not None else None
        distance = min((abs(frame - a) for a in result.anchors), default=None)
        rows.append(FrameError(frame, len(keypoints[frame]), distance, scores.mean_m if scores else None))
    return rows
