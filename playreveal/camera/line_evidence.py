"""The court lines labelled in each frame, as evidence of where the camera is (#187).

Every point of the FIBA template is only drawn to the lines of its own class, so those of other sports and
the logos on the floor do not pull. What a frame does not label (a line behind a player) costs a fixed amount.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from playreveal.camera.adjust import Equations, least_squares
from playreveal.camera.model import (
    PIXEL_MIDDLE,
    SHARED_UNKNOWNS,
    VIEW_UNKNOWNS,
    CameraViews,
    bend_jacobian,
    project,
    unbend,
)
from playreveal.config import CameraConfig
from playreveal.court.court_lines import LINE_CLASSES, line_template

_TEMPLATE_STEP_M = 0.2
_FARTHEST_PX = 31.0  # with the parts of a pixel below, what fits in a byte
_PARTS = 8
_THREADS = 8


@dataclass(frozen=True)
class LineMaps:
    """Per view and class, how far every pixel is from the middle of the nearest line."""

    distance: np.ndarray  # n x classes x height x width, in parts of a pixel (uint8)
    hidden: np.ndarray  # height x width, True under the burnt-in graphics

    def take(self, rows: Sequence[int] | np.ndarray) -> LineMaps:
        return LineMaps(self.distance[np.asarray(rows, dtype=int)], self.hidden)

    def read(
        self, views: np.ndarray, classes: np.ndarray, pixels: np.ndarray, cap: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Distance, at most *cap*, at the *pixels* (n x p x 2) of the n *views* to a line of the p *classes*.

        With whether each pixel is seen (inside the picture and not hidden) and the slope of the distance.
        """
        height, width = self.hidden.shape
        index = pixels - PIXEL_MIDDLE
        inside = np.all((index >= 1) & (index < np.array([width - 2, height - 2])), axis=-1)
        at = np.where(inside[..., None], index, 1.0)
        column, row = np.moveaxis(at.astype(int), -1, 0)
        x, y = np.moveaxis(at - at.astype(int), -1, 0).astype(np.float32)
        view, line = np.asarray(views)[:, None], np.asarray(classes)[None] - 1
        a, b, c, d = (self.distance[view, line, row + i, column + j] / np.float32(_PARTS) for i in (0, 1) for j in (0, 1))
        distance = (a * (1 - x) + b * x) * (1 - y) + (c * (1 - x) + d * x) * y
        slope = np.stack([(b - a) * (1 - y) + (d - c) * y, (c - a) * (1 - x) + (d - b) * x], axis=-1)
        slope[distance >= cap] = 0.0
        return np.minimum(distance, cap), inside & ~self.hidden[row, column], slope


def line_maps(labels: Sequence[np.ndarray], size: tuple[int, int], hidden: np.ndarray | None) -> LineMaps:
    """Maps at the analysis *size* of the class images of the line model (0: no line), of any width."""
    with ThreadPoolExecutor(_THREADS) as pool:
        distance = list(pool.map(lambda image: _class_distances(image, size), labels))
    empty = np.zeros((0, len(LINE_CLASSES) - 1, size[1], size[0]), np.uint8)
    return LineMaps(np.stack(distance) if distance else empty,
                    np.zeros((size[1], size[0]), bool) if hidden is None else hidden)


def _class_distances(labels: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    import cv2  # noqa: PLC0415 (lazy)

    zoom = labels.shape[1] / size[0]
    maps = np.empty((len(LINE_CLASSES) - 1, size[1], size[0]), np.uint8)
    for cls in range(1, len(LINE_CLASSES)):
        inside = cv2.distanceTransform((labels == cls).astype(np.uint8), cv2.DIST_L2, 5)
        middle = (inside > 0) & (inside >= cv2.dilate(inside, np.ones((3, 3), np.uint8)))
        distance = cv2.distanceTransform((~middle).astype(np.uint8), cv2.DIST_L2, 5) / zoom
        small = cv2.resize(np.minimum(distance, _FARTHEST_PX), size, interpolation=cv2.INTER_AREA)
        maps[cls - 1] = small * _PARTS
    return maps


@lru_cache(maxsize=1)
def template_points() -> tuple[np.ndarray, np.ndarray]:
    """The court lines as points on the floor (p x 3 m) and the class of each."""
    points, _, classes = line_template(_TEMPLATE_STEP_M)
    return np.column_stack([points, np.zeros(len(points))]), classes


def line_share(maps: LineMaps, views: CameraViews, cfg: CameraConfig) -> float:
    """Share of the court lines in view that the frames have where the camera says."""
    points, classes = template_points()
    pixels, in_front = project(views, points)
    distance, seen, _ = maps.read(np.arange(len(views)), classes, pixels, cfg.line_hit_px)
    seen &= in_front
    return float((seen & (distance < cfg.line_hit_px)).sum() / max(1, seen.sum()))


@dataclass(frozen=True)
class LineEvidence:
    """The lines as evidence for the solver: from *cap_px* away a line no longer pulls."""

    maps: LineMaps
    cap_px: float
    cfg: CameraConfig

    def _look(self, views: CameraViews) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Distance of each template point in each view, its weight, the slope, and the pixels."""
        points, classes = template_points()
        pixels, in_front = project(views, points)
        distance, seen, slope = self.maps.read(np.arange(len(views)), classes, pixels, self.cap_px)
        seen &= in_front
        weight = self.cfg.line_weight * seen / seen.sum(axis=1, keepdims=True).clip(self.cfg.min_line_points)
        return distance, weight, slope, pixels

    def cost(self, views: CameraViews) -> float:
        distance, weight, _, _ = self._look(views)
        return float((weight * np.log1p((distance / self.cfg.line_scale_px) ** 2)).sum())

    def equations(self, views: CameraViews) -> Equations:
        distance, weight, slope, pixels = self._look(views)
        count = len(views)
        own = np.arange(count)[:, None] * VIEW_UNKNOWNS + np.arange(VIEW_UNKNOWNS)
        shared = np.tile(count * VIEW_UNKNOWNS + np.arange(SHARED_UNKNOWNS), (count, 1))
        return least_squares(np.concatenate([own, shared], axis=1), _jacobian(views, pixels, slope), distance,
                             weight / (self.cfg.line_scale_px**2 + distance**2))


def _jacobian(views: CameraViews, pixels: np.ndarray, slope: np.ndarray) -> np.ndarray:
    """Derivative (n x p x 8) of the distances: turn and zoom of each view, position and lens."""
    points, _ = template_points()
    width = views.size[0]
    rays = np.einsum("nij,pj->npi", views.rotations, points - views.position)
    straight = unbend(pixels - np.array(views.size) / 2, views.lens, width)
    by_straight = np.einsum("npi,npij->npj", slope, bend_jacobian(straight, views.lens, width))
    depth = np.where(np.abs(rays[..., 2]) < 1e-3, 1e-3, rays[..., 2])[..., None]
    along = (by_straight * straight).sum(axis=-1, keepdims=True)
    by_ray = np.concatenate([by_straight * views.focals[:, None, None], -along], axis=-1) / depth
    radius = (straight**2).sum(axis=-1, keepdims=True) / width**2
    return np.concatenate([
        np.cross(rays, by_ray), along,
        -np.einsum("npi,nij->npj", by_ray, views.rotations),
        (slope * straight).sum(axis=-1, keepdims=True) * radius,
    ], axis=-1)
