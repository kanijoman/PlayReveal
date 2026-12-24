"""A match seen by one known camera, for the tests of `playreveal.camera`: it turns and zooms on its tripod.

The stands and the floor give features with a descriptor of their own, so two frames match where they see
the same thing; the court gives its lines, drawn as the line model would label them.
"""

from __future__ import annotations

import cv2
import numpy as np

from playreveal.camera.model import CameraViews, project
from playreveal.court.court_lines import draw_line_classes
from playreveal.court.matching import FrameFeatures
from playreveal.detection.models import BoundingBox

SIZE = (640, 360)  # px, the analysis size
POSITION = (14.6, -9.0, 5.5)  # m: half-way, high up in the stands
SCORE_BAR = (slice(320, 350), slice(240, 400))  # rows and columns


def look_at(position: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
    """Rotation (world to camera) of a camera at *position* with *target* in the middle of the picture."""
    forward = np.subtract(target, position)
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, (0.0, 0.0, 1.0))
    right = right / np.linalg.norm(right)
    return np.stack([right, np.cross(forward, right), forward])


def panning_camera(count: int, *, position: tuple[float, float, float] = POSITION, lens: float = 0.0) -> CameraViews:
    """A camera that follows the play from one basket to the other and back while it zooms in and out."""
    phase = np.linspace(0.0, 2 * np.pi, count)
    rotations = np.stack([look_at(position, (14 - 9.5 * np.cos(p), 6.5 + np.sin(3 * p), 0.5)) for p in phase])
    return CameraViews(rotations, 640 * (1.05 + 0.25 * np.sin(2 * phase + 0.4)), np.array(position), lens, SIZE)


def box_at(view: CameraViews, x_m: float, y_m: float, frame_size: tuple[int, int]) -> BoundingBox:
    """The box of someone who stands at that place of the court, in the pixels of a video of *frame_size*."""
    (feet, head), _ = (found[0] for found in project(view, np.array([[x_m, y_m, 0.0], [x_m, y_m, 1.95]])))
    feet, head = feet * frame_size / np.array(view.size), head * frame_size / np.array(view.size)
    half = 0.2 * (feet[1] - head[1])
    return BoundingBox(x_min=float(feet[0] - half), y_min=float(head[1]), x_max=float(feet[0] + half), y_max=float(feet[1]))


def scenery(seed: int, count: int = 4000) -> tuple[np.ndarray, np.ndarray]:
    """Points of the hall (metres) and a descriptor for each."""
    rng = np.random.default_rng(seed)
    points = np.column_stack([rng.uniform(-25, 53, count), rng.uniform(-3, 32, count), rng.uniform(0, 11, count)])
    points[: count // 3, 2] = 0.0  # on the floor
    return points, rng.normal(0, 60, (count, 32)).astype(np.float32)


def features_of(
    views: CameraViews, hall: tuple[np.ndarray, np.ndarray], *, noise_px: float = 0.3, seed: int = 0
) -> list[FrameFeatures]:
    """What each view sees of the hall, a little off its place as a detector leaves it."""
    points, descriptors = hall
    pixels, in_front = project(views, points)
    rng = np.random.default_rng(seed)
    found = []
    for px, front in zip(pixels, in_front, strict=True):
        seen = front & (px > 0).all(axis=1) & (px < views.size).all(axis=1)
        noisy = px[seen] - 0.5 + rng.normal(0, noise_px, (int(seen.sum()), 2))  # as OpenCV counts them
        found.append(FrameFeatures(noisy.astype(np.float32), descriptors[seen]))
    return found


def pictures_of(views: CameraViews, seed: int, *, graphics: bool = False) -> list[np.ndarray]:
    """Grey pictures of a hall painted at random, darker on the left; with a burnt-in score bar if asked for.

    The camera only turns and zooms, so the hall may as well be a painting at any distance. No lens.
    """
    painting, middle = _painting(seed), look_at(tuple(views.position), (14.0, 6.5, 0.5))
    from_painting = np.linalg.inv(_to_index(SIZE[0], (painting.shape[1], painting.shape[0])))
    pictures = []
    for rotation, focal in zip(views.rotations, views.focals, strict=True):
        matrix = _to_index(focal, views.size) @ rotation @ middle.T @ from_painting
        picture = cv2.warpPerspective(painting, matrix, views.size, flags=cv2.INTER_LINEAR)
        if graphics:
            picture[SCORE_BAR] = np.kron(np.indices((6, 32)).sum(axis=0) % 2, np.ones((5, 5))) * 215 + 20
        pictures.append(picture)
    return pictures


def _to_index(focal: float, size: tuple[int, int]) -> np.ndarray:
    """From the rays of a camera to the pixels of its picture, as OpenCV numbers them."""
    return np.array([[focal, 0, size[0] / 2 - 0.5], [0, focal, size[1] / 2 - 0.5], [0, 0, 1]])


def _painting(seed: int, size: tuple[int, int] = (3000, 1500), shapes: int = 9000) -> np.ndarray:
    rng = np.random.default_rng(seed)
    painting = np.tile(np.linspace(40, 200, size[0]), (size[1], 1)).astype(np.uint8)
    for x, y, w, h, change in zip(rng.integers(0, size[0], shapes), rng.integers(0, size[1], shapes),
                                  *rng.integers(4, 40, (2, shapes)), rng.integers(-40, 40, shapes), strict=True):
        shade = int(np.clip(40 + 160 * x / size[0] + change, 0, 255))
        cv2.rectangle(painting, (int(x), int(y)), (int(x + w), int(y + h)), shade, -1)
    return cv2.GaussianBlur(painting, (0, 0), 1.0)


def line_labels(
    views: CameraViews, width: int = 960, thickness: int = 3, *, near_sideline_m: float = 0.0
) -> list[np.ndarray]:
    """The court lines of each view as the class of every pixel (0: no line), *width* px wide.

    The near sideline may be seen so many metres inside its place, as when it is not the line that is seen.
    """
    zoom = width / views.size[0]
    labels = []
    for i in range(len(views)):

        def to_pixels(court: np.ndarray, view: int = i) -> tuple[np.ndarray, np.ndarray]:
            painted = np.column_stack([court[:, 0], np.maximum(court[:, 1], near_sideline_m), np.zeros(len(court))])
            pixels, front = project(views.take([view]), painted)
            return pixels[0] * zoom - 0.5, front[0]

        labels.append(draw_line_classes(np.zeros((round(views.size[1] * zoom), width), np.uint8), to_pixels, thickness))
    return labels
