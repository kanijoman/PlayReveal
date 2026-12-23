"""What two frames of the camera have in common: matched points, which say how it turned and zoomed (#187)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from playreveal.camera.adjust import Equations, least_squares
from playreveal.camera.model import (
    SHARED_UNKNOWNS,
    VIEW_UNKNOWNS,
    CameraViews,
    bend,
    bend_jacobian,
    from_centre,
    unbend,
)
from playreveal.config import CameraConfig
from playreveal.court.matching import FrameMotion

_MIN_DEPTH = 0.05  # a wrong start may put a point behind the camera: it still has to say where to go
_LENS_STEP = 1e-3


@dataclass(frozen=True)
class Links:
    """Matched points of m pairs of views, in pixels from the centre."""

    first: np.ndarray  # m, the view of `start`
    second: np.ndarray  # m, the view of `end`
    start: np.ndarray  # m x k x 2
    end: np.ndarray  # m x k x 2
    real: np.ndarray  # m x k, False where a link with fewer points is padded
    weight: np.ndarray  # m


def pack_links(motions: Mapping[tuple[int, int], FrameMotion], size: tuple[int, int], cfg: CameraConfig) -> Links:
    """The links in arrays: a spread sample of the points of each, weighted so that every view counts alike."""
    count, shift = cfg.link_points, from_centre(size)[:2, 2]
    start, end = np.zeros((2, len(motions), count, 2))
    real = np.zeros((len(motions), count), bool)
    for i, motion in enumerate(motions.values()):
        rows = spread_sample(motion.first, count)
        real[i, : len(rows)] = True
        start[i, : len(rows)], end[i, : len(rows)] = motion.first[rows] + shift, motion.second[rows] + shift
    pairs = np.array(list(motions), dtype=int).reshape(-1, 2)
    backing = np.array([min(m.inliers, cfg.full_weight_inliers) for m in motions.values()]) / cfg.full_weight_inliers
    return Links(pairs[:, 0], pairs[:, 1], start, end, real, _balanced(backing, pairs))


def spread_sample(points: np.ndarray, count: int) -> np.ndarray:
    """Rows of up to *count* points that cover all of them: each one the farthest from those already taken."""
    far = np.linalg.norm(points - points.mean(axis=0), axis=1)
    rows = [int(far.argmax())]
    nearest = np.linalg.norm(points - points[rows[0]], axis=1)
    while len(rows) < min(count, len(points)):
        rows.append(int(nearest.argmax()))
        nearest = np.minimum(nearest, np.linalg.norm(points - points[rows[-1]], axis=1))
    return np.array(rows)


def _balanced(weight: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """Links share the weight of their views: the part of the court most frames see must not decide alone."""
    if not len(weight):
        return weight
    views = int(pairs.max()) + 1
    total = np.bincount(pairs[:, 0], weight, views) + np.bincount(pairs[:, 1], weight, views)
    return np.asarray(weight / np.sqrt(total[pairs[:, 0]] * total[pairs[:, 1]]))


def link_errors(links: Links, views: CameraViews) -> np.ndarray:
    """Root mean square distance (px) of each link between its points and where the views put them."""
    off = _offsets(links, views)
    return np.asarray(np.sqrt((off**2).sum(axis=(1, 2)) / links.real.sum(axis=1)))


@dataclass(frozen=True)
class LinkEvidence:
    """The links as evidence for the solver: beyond a few *scale_px* a link counts as a wrong one."""

    links: Links
    scale_px: float

    def cost(self, views: CameraViews) -> float:
        return float((self.links.weight * np.log1p((link_errors(self.links, views) / self.scale_px) ** 2)).sum())

    def equations(self, views: CameraViews) -> Equations:
        links, off = self.links, _offsets(self.links, views)
        points = links.real.sum(axis=1)
        weight = links.weight / (self.scale_px**2 + (off**2).sum(axis=(1, 2)) / points) / points
        jacobian = _jacobian(links, views) * links.real[..., None, None]
        first, second = (v[:, None] * VIEW_UNKNOWNS + np.arange(VIEW_UNKNOWNS) for v in (links.first, links.second))
        lens = np.full((len(points), 1), VIEW_UNKNOWNS * len(views) + SHARED_UNKNOWNS - 1)
        rows = off.shape[1] * 2
        return least_squares(np.concatenate([first, second, lens], axis=1), jacobian.reshape(len(points), rows, -1),
                             off.reshape(len(points), rows), np.repeat(weight[:, None], rows, axis=1))


def _seen_from_second(links: Links, views: CameraViews) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The points of the first view without the lens, their rays, and those rays from the second one."""
    straight = unbend(links.start, views.lens, views.size[0])
    rays = np.concatenate([straight / views.focals[links.first][:, None, None], np.ones((*straight.shape[:2], 1))], -1)
    turned = np.einsum("mkj,mij->mki", rays, _turns(links, views))
    turned[..., 2] = turned[..., 2].clip(_MIN_DEPTH)
    return straight, rays, turned


def _turns(links: Links, views: CameraViews) -> np.ndarray:
    return np.asarray(views.rotations[links.second] @ views.rotations[links.first].transpose(0, 2, 1))


def _offsets(links: Links, views: CameraViews) -> np.ndarray:
    """Pixels (m x k x 2) from each matched point to where the views say that it should be."""
    _, _, turned = _seen_from_second(links, views)
    straight = turned[..., :2] / turned[..., 2:] * views.focals[links.second][:, None, None]
    return np.asarray((bend(straight, views.lens, views.size[0]) - links.end) * links.real[..., None])


def _jacobian(links: Links, views: CameraViews) -> np.ndarray:
    """Derivative (m x k x 2 x 9) of the offsets: turn and zoom of the first view, of the second, and the lens."""
    straight, rays, turned = _seen_from_second(links, views)
    focal, depth = views.focals[links.second][:, None, None], turned[..., 2:]
    pixels = turned[..., :2] / depth * focal
    to_pixels = np.concatenate([np.broadcast_to(np.eye(2), (*pixels.shape, 2)), -(turned[..., :2] / depth)[..., None]], -1)
    lens = bend_jacobian(pixels, views.lens, views.size[0])
    by_ray = lens @ (to_pixels * (focal / depth)[..., None])  # how a pixel follows its ray in the second view
    by_first = by_ray @ _turns(links, views)[:, None]
    zoom_first = np.concatenate([-rays[..., :2], np.zeros_like(depth)], -1)
    wider, narrower = (_offsets(links, _with_lens(views, views.lens + d)) for d in (_LENS_STEP, -_LENS_STEP))
    return np.concatenate([
        by_first @ _cross(rays), by_first @ zoom_first[..., None],
        -by_ray @ _cross(turned), lens @ pixels[..., None],
        ((wider - narrower) / (2 * _LENS_STEP))[..., None],
    ], axis=-1)


def _with_lens(views: CameraViews, lens: float) -> CameraViews:
    return CameraViews(views.rotations, views.focals, views.position, lens, views.size)


def _cross(vectors: np.ndarray) -> np.ndarray:
    """Matrices (... x 3 x 3) of the cross product by each vector."""
    x, y, z = np.moveaxis(vectors, -1, 0)
    zero = np.zeros_like(x)
    return np.stack([zero, -z, y, z, zero, -x, -y, x, zero], axis=-1).reshape(*x.shape, 3, 3)
