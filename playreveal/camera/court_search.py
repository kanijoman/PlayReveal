"""Finding the court on the map of the keyframes with nothing but its lines (#187).

The map says how the camera turned and zoomed between keyframes, so one guess of where it stands and where
it looks in one of them puts the court in all. Many random guesses are scored by how close the labelled
line pixels fall to a line of their class on the floor; the best ones are refined in the pictures.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from playreveal.camera.adjust import Equations, adjust, free_unknowns, least_squares
from playreveal.camera.keyframe_map import KeyframeMap, turned_through
from playreveal.camera.line_evidence import LineMaps, template_points
from playreveal.camera.model import (
    CAMERA_UNKNOWNS,
    PIXEL_MIDDLE,
    VIEW_UNKNOWNS,
    CameraViews,
    spread_views,
)
from playreveal.config import CameraConfig
from playreveal.court.court_lines import LINE_CLASSES, line_polylines
from playreveal.court.models import COURT_LENGTH_M, COURT_WIDTH_M

_CELL_M, _MARGIN_M = 0.05, 3.0  # of the map of the floor
_THREADS, _CHUNK = 8, 3000
_PARTS_OF_CAP = 8  # a line this part of the way to the cap already pulls as hard as it will
_MIN_DEPTH = 0.05


@dataclass(frozen=True)
class _Guesses:
    """Cameras that may have taken one of the views."""

    rotations: np.ndarray  # n x 3 x 3
    focals: np.ndarray  # n
    positions: np.ndarray  # n x 3

    def take(self, rows: np.ndarray | slice) -> _Guesses:
        return _Guesses(self.rotations[rows], self.focals[rows], self.positions[rows])


@dataclass(frozen=True)
class _LinePixels:
    """Labelled line pixels of several views, all as seen from one of them."""

    rays: np.ndarray  # p x 3, homogeneous pixels from the centre of that view
    classes: np.ndarray  # p
    weight: np.ndarray  # p


def find_court(
    found: KeyframeMap, maps: LineMaps, labels: Sequence[np.ndarray], cfg: CameraConfig
) -> CameraViews | None:
    """The camera in court axes at every member of the map; None when nothing there looks like a court.

    *maps* and *labels* (the class images they come from) are those of the members, in their order.
    """
    counts = np.array([np.bincount(image.ravel(), minlength=len(LINE_CLASSES))[1:].clip(max=cfg.rich_class_pixels).sum()
                       for image in labels])
    rich = np.flatnonzero(counts >= max(1.0, np.percentile(counts, 100 * cfg.poorer_share)))
    if not len(rich):
        return None
    picked = rich[spread_views(found.views.take(rich), cfg.search_views)]
    middle = int(picked[0])
    seen = _seen_from(found.views, middle, picked, labels, maps.hidden, cfg)
    if seen is None:
        return None
    guesses = _random_cameras(found.views.size, cfg)
    starts = _best_apart(guesses, _misses(guesses, seen, cfg), found.views.size, cfg)
    wide = np.array(spread_views(found.views, cfg.fit_views))
    fitting = _Fitting(maps.take(wide), _from_view(found.views, middle)[wide], cfg)
    with ThreadPoolExecutor(_THREADS) as pool:
        fitted = list(pool.map(fitting.refined, starts))
    best = max(fitted, key=fitting.share)
    return _in_all_views(best, found.views, middle)


def _from_view(views: CameraViews, row: int) -> np.ndarray:
    """Homographies (n x 3 x 3) from the pixels of one view to those of every other, both from the centre."""
    zoom, unzoom = (np.stack([np.diag([f**e, f**e, 1.0]) for f in views.focals]) for e in (1, -1))
    return np.asarray(zoom @ views.rotations @ views.rotations[row].T @ unzoom[row])


def _in_all_views(camera: CameraViews, views: CameraViews, row: int) -> CameraViews:
    """The camera of one view carried to all of them through the map."""
    posed = [turned_through(m, camera.rotations[0], camera.focals[0]) for m in _from_view(views, row)]
    rotations, focals = (np.array(part) for part in zip(*posed, strict=True))
    return CameraViews(rotations, focals, camera.position, camera.lens, views.size, camera.court)


def _seen_from(
    views: CameraViews, row: int, picked: np.ndarray, labels: Sequence[np.ndarray], hidden: np.ndarray, cfg: CameraConfig
) -> _LinePixels | None:
    """A sample of the line pixels of the *picked* views, the same number of each class, seen from view *row*."""
    rng, back = np.random.default_rng(0), np.linalg.inv(_from_view(views, row))
    rays, classes, weight = [], [], []
    for i in picked:
        zoom = np.array(views.size) / labels[i].shape[::-1]  # not quite the same in both: sides are whole pixels
        for cls in range(1, len(LINE_CLASSES)):
            rows, columns = np.nonzero(labels[i] == cls)
            pixels = (np.column_stack([columns, rows]) + PIXEL_MIDDLE) * zoom
            pixels = pixels[~hidden[tuple(pixels[:, ::-1].astype(int).T)]]
            if len(pixels) < cfg.min_class_pixels:
                continue
            some = pixels[rng.choice(len(pixels), min(cfg.search_points, len(pixels)), replace=False)]
            rays.append(np.column_stack([some - np.array(views.size) / 2, np.ones(len(some))]) @ back[i].T)
            classes.append(np.full(len(some), cls))
            weight.append(np.full(len(some), min(1.0, len(pixels) / cfg.full_class_pixels) / len(some)))
    if not rays:
        return None
    return _LinePixels(np.concatenate(rays), np.concatenate(classes), np.concatenate(weight))


def _random_cameras(size: tuple[int, int], cfg: CameraConfig) -> _Guesses:
    """Cameras anywhere in the stands of one side, looking somewhere on the court with the picture level."""
    rng, count = np.random.default_rng(0), cfg.search_cameras
    low, high = np.array(cfg.camera_ranges_m).T
    position = rng.uniform(low, high, (count, 3))
    target = rng.uniform((0.0, 1.0, 0.0), (COURT_LENGTH_M, COURT_WIDTH_M, 1.5), (count, 3))
    ahead = target - position
    ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
    right = np.cross(ahead, (0.0, 0.0, 1.0))
    right /= np.linalg.norm(right, axis=1, keepdims=True)
    shortest, longest = cfg.camera_focals
    focals = shortest * (longest / shortest) ** rng.uniform(size=count) * size[0]
    return _Guesses(np.stack([right, np.cross(ahead, right), ahead], axis=1), focals, position)


def _on_floor(guesses: _Guesses, rays: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where (n x p x 2 m) each guess puts the rays on the floor, and whether they come down to it."""
    turn = (guesses.rotations * _per_pixel(guesses.focals)).astype(np.float32)
    heading = np.einsum("nij,pi->npj", turn, rays.astype(np.float32))
    down = heading[..., 2] < -1e-6
    reach = -guesses.positions[:, None, 2] / np.where(down, heading[..., 2], -1.0)
    return guesses.positions[:, None, :2] + heading[..., :2] * reach[..., None], down


def _per_pixel(focals: np.ndarray) -> np.ndarray:
    return np.asarray(np.stack([1 / focals, 1 / focals, np.ones_like(focals)], axis=-1)[..., None])


def _misses(guesses: _Guesses, seen: _LinePixels, cfg: CameraConfig) -> np.ndarray:
    """Mean distance (m, capped) from the line pixels to the nearest line of their class, for each guess."""
    floor, cap = _floor_distances(), cfg.search_cap_m
    weight = (seen.weight / seen.weight.sum()).astype(np.float32)

    def of(rows: slice) -> np.ndarray:
        where, down = _on_floor(guesses.take(rows), seen.rays)
        cell = ((where + _MARGIN_M) / _CELL_M).clip(-1, 1e5).astype(np.int32)
        inside = down & (cell >= 0).all(axis=-1) & (cell < np.array(floor.shape[:0:-1])).all(axis=-1)
        column, row = np.moveaxis(np.where(inside[..., None], cell, 0), -1, 0)
        far = np.where(inside, np.minimum(floor[seen.classes[None] - 1, row, column], cap), cap)
        return np.asarray(far @ weight)

    chunks = [slice(i, i + _CHUNK) for i in range(0, len(guesses.focals), _CHUNK)]
    with ThreadPoolExecutor(_THREADS) as pool:
        return np.concatenate(list(pool.map(of, chunks)))


@lru_cache(maxsize=1)
def _floor_distances() -> np.ndarray:
    """Per class (classes x rows x columns, m), how far each cell of the floor is from its nearest line."""
    import cv2  # noqa: PLC0415 (lazy)

    rows, columns = (int((side + 2 * _MARGIN_M) / _CELL_M) + 1 for side in (COURT_WIDTH_M, COURT_LENGTH_M))
    clear = np.ones((len(LINE_CLASSES) - 1, rows, columns), np.uint8)
    for cls, line in line_polylines(_CELL_M / 2):
        cell = ((line + _MARGIN_M) / _CELL_M).round().astype(int)
        clear[cls - 1, cell[:, 1], cell[:, 0]] = 0
    return np.stack([cv2.distanceTransform(m, cv2.DIST_L2, 5) * _CELL_M for m in clear]).astype(np.float32)


def _best_apart(guesses: _Guesses, misses: np.ndarray, size: tuple[int, int], cfg: CameraConfig) -> list[CameraViews]:
    """The best guesses that put the picture on different places of the court."""
    corners = np.array([[0.0, 0.05, 1.0], [-0.3, 0.2, 1.0], [0.3, 0.2, 1.0]]) * [size[0], size[1], 1]
    order = np.argsort(misses, kind="stable")[: cfg.starts_pool * cfg.search_starts]
    where, _ = _on_floor(guesses.take(order), corners)
    kept: list[int] = []
    for i in range(len(order)):
        if len(kept) < cfg.search_starts and all(np.abs(where[i] - where[k]).max() > cfg.starts_apart_m for k in kept):
            kept.append(i)
    return [CameraViews(guesses.rotations[order[i]][None], guesses.focals[order[i]][None],
                        guesses.positions[order[i]], 0.0, size) for i in kept]


@dataclass(frozen=True)
class _Fitting:
    """Refines the camera of one view with the lines of many, joined to it by the map."""

    maps: LineMaps
    from_view: np.ndarray  # homographies from the pixels of that view to those of each map
    cfg: CameraConfig

    def look(self, camera: CameraViews, cap: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Distance (n x p) of the template to its lines in each view, *cap* where it is not seen; if it is; and
        how the distance follows the point in the pixels (homogeneous, n x p x 3) of the camera's own view."""
        points, classes = template_points(camera.court)
        rays = (points - camera.position) @ camera.rotations[0].T * np.array([camera.focals[0], camera.focals[0], 1.0])
        seen = np.einsum("nij,pj->npi", self.from_view, rays)
        in_front = seen[..., 2] > _MIN_DEPTH
        depth = np.where(in_front, seen[..., 2], 1.0)[..., None]
        pixels = seen[..., :2] / depth
        distance, inside, slope = self.maps.read(np.arange(len(seen)), classes, pixels + np.array(camera.size) / 2, cap)
        inside &= in_front
        along = np.concatenate([slope, -(slope * pixels).sum(axis=-1, keepdims=True)], axis=-1) / depth
        by_ray = np.einsum("npi,nij->npj", along * inside[..., None], self.from_view)
        return np.where(inside, distance, cap), inside, by_ray

    def share(self, camera: CameraViews) -> float:
        """Share of the lines in view that are where the camera says; none if hardly any is in view."""
        distance, seen, _ = self.look(camera, self.cfg.line_hit_px)
        enough = seen.sum() >= self.cfg.min_line_points * len(seen)
        return float((seen & (distance < self.cfg.line_hit_px)).sum() / seen.sum()) if enough else 0.0

    def refined(self, camera: CameraViews) -> CameraViews:
        for cap in self.cfg.fit_caps_px:
            _, seen, _ = self.look(camera, cap)
            camera = adjust(camera, [_CourtInAllViews(self, cap, seen)], free_unknowns(1, position=True), self.cfg)
        return camera


@dataclass(frozen=True)
class _CourtInAllViews:
    """The lines of all the views as evidence for the camera of one: those in view at first, to the end."""

    fitting: _Fitting
    cap: float
    seen: np.ndarray

    @property
    def _scale(self) -> float:
        return max(self.fitting.cfg.min_fit_scale_px, self.cap / _PARTS_OF_CAP)

    def _weight(self) -> np.ndarray:
        return np.asarray(self.seen / self.seen.sum(axis=1, keepdims=True).clip(1))

    def cost(self, views: CameraViews) -> float:
        off = self.fitting.look(views, self.cap)[0] / self._scale
        return float((self._weight() * 2 * (np.sqrt(1 + off**2) - 1)).sum())

    def equations(self, views: CameraViews) -> Equations:
        distance, _, by_pixel = self.fitting.look(views, self.cap)
        off, focal = distance / self._scale, np.array([views.focals[0], views.focals[0], 1.0])
        rays = (template_points(views.court)[0] - views.position) @ views.rotations[0].T
        by_ray = by_pixel * focal / self._scale
        slope = np.concatenate([
            np.cross(rays, by_ray), (by_ray[..., :2] * rays[..., :2]).sum(axis=-1, keepdims=True),
            -by_ray @ views.rotations[0], np.zeros((*off.shape, 1)),
        ], axis=-1)
        weight = self._weight() / np.sqrt(1 + off**2)
        unknowns = np.arange(VIEW_UNKNOWNS + CAMERA_UNKNOWNS)[None]
        return least_squares(unknowns, slope.reshape(1, off.size, -1), off.reshape(1, -1), weight.reshape(1, -1))
