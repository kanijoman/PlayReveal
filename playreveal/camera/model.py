"""The camera of a match: every frame it takes is a rotation and a focal from one position (#187).

World axes are the court's in metres (as in `court.models.CourtPoint`) with z up. The camera's own are x
right, y down and z forward, so it sees the point X at ``y = R (X - C)``. One radial term, the same for the
whole match, stands for the lens. The rest of the package measures pixels from the centre of the picture;
only `project`, `to_floor` and `image_to_court` speak of the picture's own, from its top left corner. Either
way they are lengths, the first pixel spans 0 to 1, so that they scale with the picture: OpenCV, which numbers
the pixels, says 0 for the middle of the first one (`PIXEL_MIDDLE` less).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from playreveal.court.models import OFFICIAL_COURT, CourtSize

VIEW_UNKNOWNS = 4  # a small turn (3) and the logarithm of the focal
CAMERA_UNKNOWNS = 4  # shared by every view: the position (3) and the lens
SHARED_UNKNOWNS = CAMERA_UNKNOWNS + 2  # and, after them, the length and the width of the court
POSITION = slice(VIEW_UNKNOWNS, VIEW_UNKNOWNS + 3)  # of the unknowns of a view and the camera (`by_unknowns`)
PIXEL_MIDDLE = 0.5
_MAX_LOG_ZOOM = 0.3  # of one step of the solver: a focal must not run away before the rest catches up
_MIN_DEPTH_M = 0.1
_LEAST_DEPTH = 1e-3  # to divide by
_LENS_REACH = 1.1  # widths from the centre: farther out the radial term folds points back into the picture
_UNBEND_STEPS = 8  # fixed point: 1e-4 px at the corners of the picture with the strongest lens of the bench
_ZOOM_WEIGHT = 0.35  # of a zoom of e against a turn of one radian, to tell views apart
_FLOOR_GRID_M = 1.0
_FLOOR_MARGIN_M = 2.0
_MIN_FLOOR_POINTS = 12


@dataclass(frozen=True)
class CameraViews:
    """The same camera in n frames, and the court it sees."""

    rotations: np.ndarray  # n x 3 x 3, world to camera
    focals: np.ndarray  # n, px
    position: np.ndarray  # 3, m
    lens: float  # a pixel p from the centre is seen at p (1 + lens |p|² / width²)
    size: tuple[int, int]  # width and height of the picture, px
    court: CourtSize = OFFICIAL_COURT

    def __len__(self) -> int:
        return len(self.focals)

    def take(self, index: Sequence[int] | np.ndarray) -> CameraViews:
        """Only those views, in that order."""
        rows = np.asarray(index, dtype=int)
        return CameraViews(self.rotations[rows], self.focals[rows], self.position, self.lens, self.size, self.court)

    def moved(self, step: np.ndarray) -> CameraViews:
        """The camera after a step of the solver: `VIEW_UNKNOWNS` per view, then `SHARED_UNKNOWNS`."""
        turns = step[:-SHARED_UNKNOWNS].reshape(-1, VIEW_UNKNOWNS)
        zoom = np.exp(turns[:, 3].clip(-_MAX_LOG_ZOOM, _MAX_LOG_ZOOM))
        x, y, z, lens, longer, wider = step[-SHARED_UNKNOWNS:].tolist()
        return CameraViews(
            Rotation.from_rotvec(turns[:, :3]).as_matrix() @ self.rotations,
            self.focals * zoom,
            self.position + (x, y, z),
            self.lens + lens,
            self.size,
            CourtSize(self.court.length_m + longer, self.court.width_m + wider),
        )


def from_centre(size: tuple[int, int]) -> np.ndarray:
    """What takes the pixels of a picture as OpenCV numbers them to lengths from its centre (3 x 3)."""
    shift = PIXEL_MIDDLE - np.array(size) / 2
    return np.array([[1, 0, shift[0]], [0, 1, shift[1]], [0, 0, 1.0]])


def _where_they_look(views: CameraViews) -> np.ndarray:
    return np.column_stack([views.rotations[:, 2], _ZOOM_WEIGHT * np.log(views.focals)])


def spread_views(views: CameraViews, count: int) -> list[int]:
    """Up to *count* views that cover how the camera turned and zoomed, the one in the middle first."""
    where = _where_they_look(views)
    picked = [int(np.linalg.norm(where - np.median(where, axis=0), axis=1).argmin())]
    nearest = np.linalg.norm(where - where[picked[0]], axis=1)
    while len(picked) < min(count, len(views)):
        nearest[picked[-1]] = -1.0  # taken, even if another one looks exactly there
        picked.append(int(nearest.argmax()))
        nearest = np.minimum(nearest, np.linalg.norm(where - where[picked[-1]], axis=1))
    return picked


def closest_views(views: CameraViews, to: CameraViews, count: int) -> list[int]:
    """The *count* views that look the most like the only one of *to*, in the same axes."""
    apart = np.linalg.norm(_where_they_look(views) - _where_they_look(to), axis=1)
    return [int(i) for i in np.argsort(apart, kind="stable")[:count]]


def bend(pixels: np.ndarray, lens: float, width: float) -> np.ndarray:
    """Where the lens puts the pixels (from the centre) of a perfect pinhole camera."""
    return np.asarray(pixels * (1 + lens * (pixels**2).sum(axis=-1, keepdims=True) / width**2))


def unbend(pixels: np.ndarray, lens: float, width: float) -> np.ndarray:
    """The inverse of `bend`."""
    straight = pixels
    for _ in range(_UNBEND_STEPS if lens else 0):
        straight = pixels / (1 + lens * (straight**2).sum(axis=-1, keepdims=True) / width**2)
    return straight


def bend_jacobian(pixels: np.ndarray, lens: float, width: float) -> np.ndarray:
    """Derivative (2 x 2) of `bend` at each pixel."""
    outer = 2 * lens / width**2 * pixels[..., :, None] * pixels[..., None, :]
    stretch = 1 + lens * (pixels**2).sum(axis=-1) / width**2
    return np.asarray(outer + stretch[..., None, None] * np.eye(2))


def _rays(views: CameraViews, points: np.ndarray) -> np.ndarray:
    """The way (n x p x 3, in the axes of each view) to the p world points: the same for all, or p of each view."""
    return np.asarray((points - views.position) @ views.rotations.transpose(0, 2, 1))


def project(views: CameraViews, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pixels (n x p x 2) where each view sees the p world points (p x 3, or n x p x 3 if each view has its own),
    and whether they are in front of it."""
    width = views.size[0]
    seen = _rays(views, points)
    in_front = seen[..., 2] > _MIN_DEPTH_M
    depth = np.where(in_front, seen[..., 2], _MIN_DEPTH_M)[..., None]
    straight = seen[..., :2] / depth * views.focals[:, None, None]
    in_front &= (straight**2).sum(axis=-1) < (_LENS_REACH * width) ** 2
    return bend(straight, views.lens, width) + np.array(views.size) / 2, in_front


def by_unknowns(views: CameraViews, points: np.ndarray, pixels: np.ndarray, slope: np.ndarray) -> np.ndarray:
    """Derivative (n x p x 8) of what changes by *slope* (n x p x 2) with the *pixels* where the views see *points*.

    By the unknowns of the solver, as `CameraViews.moved` takes them: the turn and zoom of each view, then the
    position and the lens. Points as in `project`, whose pixels these are.
    """
    width, rays = views.size[0], _rays(views, points)
    straight = unbend(pixels - np.array(views.size) / 2, views.lens, width)
    by_straight = np.einsum("npi,npij->npj", slope, bend_jacobian(straight, views.lens, width))
    depth = np.where(np.abs(rays[..., 2]) < _LEAST_DEPTH, _LEAST_DEPTH, rays[..., 2])[..., None]
    along = (by_straight * straight).sum(axis=-1, keepdims=True)
    by_ray = np.concatenate([by_straight * views.focals[:, None, None], -along], axis=-1) / depth
    radius = (straight**2).sum(axis=-1, keepdims=True) / width**2
    return np.concatenate([
        np.cross(rays, by_ray), along,
        -by_ray @ views.rotations,
        (slope * straight).sum(axis=-1, keepdims=True) * radius,
    ], axis=-1)


def to_floor(views: CameraViews, pixels: np.ndarray) -> np.ndarray:
    """Where on the floor (p x 2, court metres) is each of the p pixels: seen by a view each, or all by the only one.

    The inverse of `project` for what is on the floor. NaN from the horizon up, where there is none.
    """
    straight = unbend(pixels - np.array(views.size) / 2, views.lens, views.size[0])
    towards = np.column_stack([straight / views.focals[:, None], np.ones(len(pixels))])
    rays = (towards[:, None] @ views.rotations)[:, 0]
    drop = np.where(rays[:, 2] < 0, rays[:, 2], np.nan)
    return np.asarray(views.position[:2] - views.position[2] * rays[:, :2] / drop[:, None])


def image_to_court(views: CameraViews) -> np.ndarray:
    """Homography (n x 3 x 3) from the pixels of each view to the floor, in court metres.

    A homography cannot bend with the lens: it is the one that fits best the part of the floor in view.
    """
    import cv2  # noqa: PLC0415 (lazy)

    floor = _floor_grid(views.court)
    pixels, in_front = project(views, np.column_stack([floor, np.zeros(len(floor))]))
    inside = in_front & (pixels >= 0).all(axis=-1) & (pixels <= np.array(views.size)).all(axis=-1)
    matrices = _straight_homographies(views)
    if views.lens:
        for i, seen in enumerate(inside):
            if seen.sum() >= _MIN_FLOOR_POINTS:
                fitted, _ = cv2.findHomography(pixels[i, seen], floor[seen], 0)
                matrices[i] = matrices[i] if fitted is None else fitted
    return matrices


def _floor_grid(court: CourtSize) -> np.ndarray:
    axes = [np.arange(-_FLOOR_MARGIN_M, end + _FLOOR_MARGIN_M + 1e-9, _FLOOR_GRID_M) for end in court]
    return np.stack(np.meshgrid(*axes), axis=-1).reshape(-1, 2)


def _straight_homographies(views: CameraViews) -> np.ndarray:
    """The same without the lens, which is exact and needs nothing in view."""
    shift = np.tile(np.eye(3), (len(views), 1, 1))
    shift[:, 2] = 0.0
    to_camera = np.concatenate(
        [views.rotations[:, :, :2], -(views.rotations @ views.position)[:, :, None]], axis=2
    )
    to_camera[:, :2] *= views.focals[:, None, None]
    to_camera[:, :2] += np.array(views.size)[None, :, None] / 2 * to_camera[:, 2:]
    return np.asarray(np.linalg.inv(to_camera))  # not over its last term: 0 if the horizon goes through the corner
