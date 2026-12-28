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

from playreveal.camera.adjust import Equations, court_unknowns, least_squares, unknowns_of
from playreveal.camera.model import PIXEL_MIDDLE, POSITION, CameraViews, by_unknowns, project
from playreveal.config import CameraConfig
from playreveal.court.court_lines import LINE_CLASSES, line_polylines
from playreveal.court.models import CourtSize

_TEMPLATE_STEP_M, _FINE_STEP_M = 0.2, 0.02
_SIZE_STEP_M = 0.01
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


@lru_cache(maxsize=8)
def template_points(court: CourtSize) -> tuple[np.ndarray, np.ndarray]:
    """The lines of a *court* as points on the floor (p x 3 m) and the class of each: as many, whatever it measures."""
    points, classes = [], []
    for (cls, line), (_, official) in zip(line_polylines(_FINE_STEP_M, court), line_polylines(_TEMPLATE_STEP_M), strict=True):
        along = np.linspace(0, len(line) - 1, len(official))
        points.append(np.column_stack([np.interp(along, np.arange(len(line)), axis) for axis in line.T] + [np.zeros(len(along))]))
        classes.append(np.full(len(along), cls))
    return np.concatenate(points), np.concatenate(classes)


def _by_size(court: CourtSize) -> np.ndarray:
    """How the points of the template follow the length and the width of the court (2 x p x 3)."""
    steps = np.eye(2) * _SIZE_STEP_M
    return np.stack([template_points(CourtSize(*(court + d)))[0] - template_points(CourtSize(*(court - d)))[0] for d in steps]
                    ) / (2 * _SIZE_STEP_M)


def line_share(maps: LineMaps, views: CameraViews, cfg: CameraConfig) -> float:
    """Share of the court lines in view that the frames have where the camera says."""
    points, classes = template_points(views.court)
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
        points, classes = template_points(views.court)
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
        by_camera = by_unknowns(views, template_points(views.court)[0], pixels, slope)
        by_point = -by_camera[..., POSITION]  # a point that moves is seen as if the camera moved the other way
        by_court = np.einsum("npi,spi->nps", by_point, _by_size(views.court))
        unknowns = np.column_stack([unknowns_of(np.arange(len(views)), len(views)), np.tile(court_unknowns(len(views)), (len(views), 1))])
        return least_squares(unknowns, np.concatenate([by_camera, by_court], axis=-1), distance,
                             weight / (self.cfg.line_scale_px**2 + distance**2))
