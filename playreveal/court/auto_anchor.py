"""Automatic anchor of a shot, without manual points (#175).

Every frame of a shot is registered on its middle frame (the reference, `propagation`). The court
keypoint model's landmarks of the sampled frames are carried there and fitted together (one model
error per frame is outvoted by the others), and that homography is brought to the precision of the
court lines (`line_fit`). Each frame's court is then the anchor composed with its registration.

Pixel spaces: registrations and grey frames at the analysis width (`scale` = analysis / real);
keypoints in real pixels; the line maps carry their own scale.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from playreveal.config import AutoAnchorConfig, CourtLineFitConfig, CourtTrackingConfig
from playreveal.court.landmarks import LANDMARKS_BY_ID
from playreveal.court.line_fit import LineMaps, fit_to_lines_multistart
from playreveal.court.propagation import propagate

Keypoints = Mapping[int, Mapping[str, tuple[float, float]]]


@dataclass(frozen=True)
class Shot:
    start: int  # frames numbered from 1, both ends included
    end: int
    reference: int


@dataclass(frozen=True)
class ShotCalibration:
    shot: Shot
    homographies: dict[int, np.ndarray]  # frame -> analysis pixels -> court metres
    score: float  # line fit score of the reference frame


def plan_shots(n_frames: int, cuts: Sequence[int]) -> list[Shot]:
    """Shots between the cuts (first frames of the shots after the first), referenced on their middle."""
    edges = [1, *cuts, n_frames + 1]
    return [Shot(a, b - 1, (a + b - 1) // 2) for a, b in zip(edges, edges[1:], strict=False) if b > a]


def sample_frames(shots: Sequence[Shot], step: int) -> set[int]:
    """Frames the keypoint model runs on: every `step` frames of each shot, and its reference."""
    return {f for shot in shots for f in range(shot.start, shot.end + 1, step)} | {s.reference for s in shots}


def _triangle_m2(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    return float(abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) / 2)


def has_well_spread_quad(court: np.ndarray, min_triangle_m2: float) -> bool:
    """True when four of the court points have no three on (or near) a line.

    Four points with three on a line still give a homography, free along that line. Repeated points
    (the same landmark seen in many frames) are checked once.
    """
    distinct = np.unique(np.round(np.asarray(court, float), 3), axis=0)
    return any(
        all(_triangle_m2(*triple) >= min_triangle_m2 for triple in combinations(quad, 3))
        for quad in combinations(distinct, 4)
    )


def register_shot(grays: Sequence[np.ndarray], shot: Shot, cfg: CourtTrackingConfig,
                  overlay: np.ndarray | None) -> dict[int, np.ndarray]:
    """Per frame reached, the homography from its pixels to the reference frame's (``grays[k - 1]`` is frame k)."""
    walks = [
        [(f, grays[f - 1]) for f in range(shot.reference, shot.end + 1)],
        [(f, grays[f - 1]) for f in range(shot.reference, shot.start - 1, -1)],
    ]
    registrations: dict[int, np.ndarray] = {}
    for walk in walks:
        registrations |= propagate(np.eye(3), walk, cfg, overlay)
    return registrations


def pooled_homography(keypoints: Keypoints, registrations: Mapping[int, np.ndarray], cfg: AutoAnchorConfig,
                      track: CourtTrackingConfig) -> np.ndarray | None:
    """Reference pixels -> court, fitted to the landmarks of every registered frame (same pixels as the
    registrations). None with too few points or when the agreeing ones do not pin the court down."""
    import cv2  # noqa: PLC0415 (lazy)

    src, dst = [], []
    for frame, points in keypoints.items():
        if frame not in registrations:
            continue
        for lid, (u, v) in points.items():
            p = registrations[frame] @ np.array([u, v, 1.0])
            src.append(p[:2] / p[2])
            dst.append((LANDMARKS_BY_ID[lid].x_m, LANDMARKS_BY_ID[lid].y_m))
    if len(src) < cfg.min_pooled_points:
        return None
    court = np.asarray(dst, dtype=np.float64)
    matrix, mask = cv2.findHomography(np.asarray(src, dtype=np.float64), court, cv2.RANSAC, cfg.pooled_ransac_m)
    if matrix is None or not has_well_spread_quad(court[mask.ravel() > 0], track.anchor_min_triangle_m2):
        return None
    return np.asarray(matrix, dtype=np.float64)


def calibrate_shot(shot: Shot, registrations: Mapping[int, np.ndarray], keypoints: Keypoints, maps: LineMaps,
                   scale: float, overlay: np.ndarray | None, cfg: AutoAnchorConfig, fit_cfg: CourtLineFitConfig,
                   track: CourtTrackingConfig) -> ShotCalibration | None:
    """The court of every registered frame of the shot, from its keypoints (real pixels) and the line
    maps of its reference frame. None when the keypoints or the lines do not place the court."""
    import cv2  # noqa: PLC0415 (lazy)

    analysis = {f: {lid: (u * scale, v * scale) for lid, (u, v) in pts.items()} for f, pts in keypoints.items()}
    pooled = pooled_homography(analysis, registrations, cfg, track)
    if pooled is None:
        return None
    to_analysis = np.diag([scale, scale, 1.0])
    if overlay is not None:
        overlay = cv2.resize(overlay.astype(np.uint8), maps.distance.shape[:0:-1], interpolation=cv2.INTER_NEAREST)
    fit = fit_to_lines_multistart(pooled @ to_analysis, maps, fit_cfg, overlay)
    if fit is None:
        return None
    anchor = fit.homography @ np.linalg.inv(to_analysis)
    homographies = {}
    for frame, registration in registrations.items():
        matrix = anchor @ registration
        homographies[frame] = matrix / matrix[2, 2]
    return ShotCalibration(shot, homographies, fit.score)
