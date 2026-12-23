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

Agreeing is not being checked (#185): a node the others place only loosely (they gather around the
centre circle, or three of them lie on one line) would agree as well from tens of pixels away. So a
node counts as checked only when, with the other clicks off by the click noise, the place the others
give it moves less than half the threshold: a node off by the threshold then stands out.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import combinations, islice

import numpy as np

from playreveal.config import CourtTrackingConfig
from playreveal.court.auto_anchor import has_well_spread_quad
from playreveal.court.landmarks import LANDMARKS_BY_ID
from playreveal.evaluation.court_draft import MIN_PLACED_POINTS, fit_homography, project

MIN_CHECKED_NODES = MIN_PLACED_POINTS + 1  # with exactly 4 the fit is exact: nothing to compare
MIN_CONSENSUS = MIN_PLACED_POINTS + 1  # agreeing nodes needed to call the others wrong
_MAX_QUADS = 3000  # 25 nodes give 12 650 sets of 4: an even sample of them is plenty
_STEP_PX = 0.5  # click shift of the finite differences that measure how loosely a node is placed


@dataclass(frozen=True)
class NodeCheck:
    """What the nodes of one frame say about each other."""

    # True: at least MIN_CONSENSUS nodes agree; False: no four place enough of the others, so it
    # cannot be told which is wrong; None: too few nodes or no four well spread, nothing checked.
    agreed: bool | None
    deviating: list[tuple[str, float]] = field(default_factory=list)  # (id, px) off the agreeing ones, worst first
    unchecked: list[str] = field(default_factory=list)  # agreeing nodes the others place too loosely, sorted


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


def _agreeing(placed: Mapping[str, tuple[float, float]], threshold_px: float, min_triangle_m2: float
              ) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray | None] | None:
    """Names, court metres, pixels and the mask of the agreeing nodes (None when fewer than
    MIN_CONSENSUS agree); None when the nodes cannot be checked at all."""
    checkable = _checkable(placed, min_triangle_m2)
    if checkable is None:
        return None
    names, court, pixels = checkable
    agree = _consensus(court, pixels, threshold_px, min_triangle_m2)
    return names, court, pixels, (agree if agree is not None and agree.sum() >= MIN_CONSENSUS else None)


def _off(names: list[str], court: np.ndarray, pixels: np.ndarray, agree: np.ndarray,
         threshold_px: float) -> list[tuple[str, float]]:
    """(id, px) of the nodes left out of the agreement and off the court of the agreeing ones, worst first."""
    if agree.all():
        return []
    matrix = fit_homography(court[agree], pixels[agree])
    if matrix is None:
        return []
    deviation = np.linalg.norm(project(matrix, court) - pixels, axis=1)
    found = [(names[i], float(deviation[i])) for i in np.flatnonzero(~agree) if deviation[i] > threshold_px]
    return sorted(found, key=lambda item: -item[1])


def deviating_landmarks(
    placed: Mapping[str, tuple[float, float]], *, threshold_px: float,
    min_triangle_m2: float = CourtTrackingConfig().anchor_min_triangle_m2,
) -> list[tuple[str, float]]:
    """(landmark id, deviation in px) of every node off the court of the others, worst first."""
    found = _agreeing(placed, threshold_px, min_triangle_m2)
    if found is None:
        return []
    names, court, pixels, agree = found
    return [] if agree is None else _off(names, court, pixels, agree, threshold_px)


def _placed_by(court: np.ndarray, pixels: np.ndarray, target: np.ndarray) -> np.ndarray | None:
    """Pixel where the court of *court*/*pixels* puts the court point *target*."""
    matrix = fit_homography(court, pixels)
    return None if matrix is None else project(matrix, target[None, :])[0]


def _placement_spread(court: np.ndarray, pixels: np.ndarray, agree: np.ndarray, node: int, *,
                     click_noise_px: float, min_triangle_m2: float) -> float:
    """How far (px, root mean square) the place the other agreeing nodes give *node* moves when each of
    their clicks is off by *click_noise_px*: linearised by finite differences, so deterministic.
    Infinite when the others fix no court."""
    others = agree & (np.arange(len(court)) != node)
    rest_court, rest_pixels = court[others], pixels[others]
    if not has_well_spread_quad(rest_court, min_triangle_m2):
        return math.inf
    base = _placed_by(rest_court, rest_pixels, court[node])
    if base is None:
        return math.inf
    total = 0.0
    for index in np.ndindex(rest_pixels.shape):
        moved = rest_pixels.copy()
        moved[index] += _STEP_PX
        shifted = _placed_by(rest_court, moved, court[node])
        if shifted is None:
            return math.inf
        total += float(np.sum(((shifted - base) / _STEP_PX) ** 2))
    return click_noise_px * math.sqrt(total)


def check_nodes(
    placed: Mapping[str, tuple[float, float]], *, threshold_px: float, click_noise_px: float,
    min_triangle_m2: float = CourtTrackingConfig().anchor_min_triangle_m2,
) -> NodeCheck:
    """Whether the nodes agree, which deviate and which agree with nothing really checking them: the
    others place them so loosely that a node off by *threshold_px* would agree too (see the module)."""
    found = _agreeing(placed, threshold_px, min_triangle_m2)
    if found is None:
        return NodeCheck(agreed=None)
    names, court, pixels, agree = found
    if agree is None:
        return NodeCheck(agreed=False)
    deviating = _off(names, court, pixels, agree, threshold_px)
    off = {name for name, _ in deviating}
    # Every node not called wrong, also one the largest agreement left out that came under the threshold.
    loose = [name for i, name in enumerate(names) if name not in off
             and 2 * _placement_spread(court, pixels, agree, i, click_noise_px=click_noise_px,
                                       min_triangle_m2=min_triangle_m2) > threshold_px]
    return NodeCheck(agreed=True, deviating=deviating, unchecked=loose)
