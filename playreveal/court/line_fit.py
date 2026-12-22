"""Fit an image -> court homography to the court lines seen in a frame (#172).

Each point of the FIBA template is pulled only by the pixels of its own line class (sideline,
key, three-point line...), so the markings of other sports and the logos on the floor do not
attract it. The fit moves the image positions of four court corners (8 parameters, in pixels)
by robust least squares on per-class distance maps, from coarse to fine; several starts shifted
on the court are tried and the best-scoring one is kept.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from playreveal.config import CourtLineFitConfig
from playreveal.court.court_lines import LINE_CLASSES, line_template

N_LINE_CLASSES = len(LINE_CLASSES) - 1


@dataclass(frozen=True)
class LineMaps:
    """Per-class line evidence of one frame, at `scale` map pixels per full-resolution pixel."""

    distance: np.ndarray  # (classes, h, w): distance (px) to the nearest pixel of each class
    scale: float
    probability: np.ndarray | None = None  # (classes, h, w) in [0, 1], optional


@dataclass(frozen=True)
class LineFit:
    homography: np.ndarray  # full-resolution image pixels -> court metres
    score: float  # share of the template points in view lying on their line
    visible_points: int


def distance_maps(labels: np.ndarray) -> np.ndarray:
    """Distance (px, float64) from every pixel to the nearest pixel of each line class of a class-id image."""
    import cv2  # noqa: PLC0415 (lazy)

    return np.stack([
        cv2.distanceTransform((labels != cls).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float64)
        for cls in range(1, N_LINE_CLASSES + 1)
    ])


def court_to_image(image_to_court: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Inverse homography with its sign fixed so that the court in front of the camera has w > 0.

    A homography is defined up to scale, sign included: the plain inverse can give w < 0 for every
    visible point.
    """
    h, w = shape
    forward = np.asarray(image_to_court, float)
    inverse = np.linalg.inv(forward)
    centre = forward @ np.array([w / 2, h / 2, 1.0])
    return inverse if (inverse @ (centre / centre[2]))[2] > 0 else -inverse


def homography_from_corners(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Homography from 4 point pairs in float64 (cv2.getPerspectiveTransform truncates to float32)."""
    rows, rhs = [], []
    for (x, y), (u, v) in zip(np.asarray(src, float), np.asarray(dst, float), strict=True):
        rows += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        rhs += [u, v]
    return np.append(np.linalg.solve(np.array(rows), np.array(rhs)), 1.0).reshape(3, 3)


def _oriented(court_to_image: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """The same homography with the sign that puts the court point *seen* in front of the camera.

    `homography_from_corners` fixes h33 = 1, which is the depth of the court origin: when the origin is
    behind the camera (a close camera turned to the far basket) every visible depth comes out negative.
    """
    return court_to_image if (court_to_image @ np.append(seen, 1.0))[2] > 0 else -court_to_image


def _project(homography: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    q = np.c_[points, np.ones(len(points))] @ homography.T
    return q[:, :2] / q[:, 2:3], q[:, 2]


def _central_jacobian(fun: Callable[[np.ndarray], np.ndarray], x: np.ndarray, step: float) -> np.ndarray:
    """Central differences with a pixel-sized step: the maps are piecewise linear per pixel, and
    SciPy's default 1e-8 step reads zero slope on them."""
    columns = []
    for i in range(len(x)):
        e = np.zeros_like(x)
        e[i] = step
        columns.append((fun(x + e) - fun(x - e)) / (2 * step))
    return np.stack(columns, axis=1)


@lru_cache(maxsize=4)
def _template(step: float) -> tuple[np.ndarray, np.ndarray]:
    points, _, classes = line_template(step)
    return points, classes - 1


def _sample(maps: np.ndarray, classes: np.ndarray, pixels: np.ndarray, outside: float) -> np.ndarray:
    from scipy.ndimage import map_coordinates  # noqa: PLC0415 (lazy)

    out = np.full(len(pixels), outside)
    for cls in np.unique(classes):
        sel = classes == cls
        out[sel] = map_coordinates(maps[cls], [pixels[sel, 1], pixels[sel, 0]], order=1, mode="constant", cval=outside)
    return out


def _in_view(cfg: CourtLineFitConfig, inverse: np.ndarray, shape: tuple[int, int],
             overlay: np.ndarray | None) -> tuple[np.ndarray, np.ndarray] | None:
    """Template points (and their classes) seen in the frame and not under the overlay."""
    points, classes = _template(cfg.template_step_m)
    h, w = shape
    px, depth = _project(inverse, points)
    seen = (depth > 0) & (px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= 0) & (px[:, 1] < h)
    if overlay is not None:
        idx = np.clip(px[seen].astype(int), 0, [w - 1, h - 1])
        seen[np.flatnonzero(seen)] = overlay[idx[:, 1], idx[:, 0]] == 0
    extent = np.ptp(points[seen], axis=0) if seen.any() else np.zeros(2)
    if seen.sum() < cfg.min_visible_points or extent.min() < cfg.min_extent_m:
        return None
    return points[seen], classes[seen]


def _cost_maps(maps: LineMaps, cfg: CourtLineFitConfig) -> np.ndarray:
    cost = np.asarray(maps.distance, dtype=np.float64)
    if maps.probability is not None and cfg.probability_weight_px > 0:
        cost = cost + cfg.probability_weight_px * (1.0 - np.asarray(maps.probability, dtype=np.float64))
    return cost


def _corners(points: np.ndarray) -> np.ndarray:
    (x0, y0), (x1, y1) = points.min(axis=0), points.max(axis=0)
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


def _refine_corners(cfg: CourtLineFitConfig, cost: np.ndarray, points: np.ndarray, classes: np.ndarray,
                    corners: np.ndarray, start: np.ndarray) -> np.ndarray:
    """Image positions of the court `corners` that put every template point on its line."""
    from scipy.optimize import least_squares  # noqa: PLC0415 (lazy)

    base, seen = start.copy(), points.mean(axis=0)
    for cap in cfg.coarse_to_fine_px:
        capped = np.minimum(cost, cap)

        def residuals(x: np.ndarray, capped: np.ndarray = capped, cap: float = cap, base: np.ndarray = base) -> np.ndarray:
            px, depth = _project(_oriented(homography_from_corners(corners, base + x.reshape(4, 2)), seen), points)
            r = _sample(capped, classes, px, cap)
            r[depth <= 0] = cap
            return r

        step = least_squares(
            residuals, np.zeros(8), jac=lambda x, f=residuals: _central_jacobian(f, x, cfg.jacobian_step_px),
            loss="soft_l1", f_scale=max(cfg.min_robust_scale_px, cap * cfg.robust_scale_fraction),
            max_nfev=cfg.max_evaluations,
        ).x
        base = base + step.reshape(4, 2)
    return base


def fit_to_lines(initial: np.ndarray, maps: LineMaps, cfg: CourtLineFitConfig,
                 overlay: np.ndarray | None = None) -> LineFit | None:
    """Fit from one start. `initial` maps full-resolution pixels to the court; `overlay` (at the
    scale of the maps) marks graphics burnt into the picture. None when too little court is in view."""
    shape = maps.distance.shape[1:]
    scale = np.diag([maps.scale, maps.scale, 1.0])
    inverse = court_to_image(np.asarray(initial, float) @ np.linalg.inv(scale), shape)
    view = _in_view(cfg, inverse, shape, overlay)
    if view is None:
        return None
    points, classes = view
    corners = _corners(points)
    fitted = _refine_corners(cfg, _cost_maps(maps, cfg), points, classes, corners, _project(inverse, corners)[0])
    inverse = _oriented(homography_from_corners(corners, fitted), points.mean(axis=0))
    on_line = _sample(np.asarray(maps.distance, float), classes, _project(inverse, points)[0], np.inf) < cfg.score_px
    return LineFit(homography=np.linalg.inv(inverse) @ scale, score=float(on_line.mean()), visible_points=len(points))


def fit_to_lines_multistart(initial: np.ndarray, maps: LineMaps, cfg: CourtLineFitConfig,
                            overlay: np.ndarray | None = None) -> LineFit | None:
    """Best-scoring fit over the starts in `cfg.start_offsets_m` (court metres added to `initial`)."""
    fits = []
    for dx, dy in cfg.start_offsets_m:
        shift = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]])
        fit = fit_to_lines(shift @ np.asarray(initial, float), maps, cfg, overlay)
        if fit is not None:
            fits.append(fit)
    return max(fits, key=lambda f: f.score) if fits else None
