"""A match seen by one known camera, for the tests of `playreveal.camera`: it turns and zooms on its tripod.

The stands and the floor give features with a descriptor of their own, so two frames match where they see
the same thing; the court gives its lines, drawn as the line model would label them.
"""

from __future__ import annotations

import numpy as np

from playreveal.camera.model import CameraViews, project
from playreveal.court.court_lines import draw_line_classes
from playreveal.court.matching import FrameFeatures

SIZE = (640, 360)  # px, the analysis size
POSITION = (14.6, -9.0, 5.5)  # m: half-way, high up in the stands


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


def line_labels(views: CameraViews, width: int = 960, thickness: int = 3) -> list[np.ndarray]:
    """The court lines of each view as the class of every pixel (0: no line), *width* px wide."""
    zoom = width / views.size[0]
    labels = []
    for i in range(len(views)):

        def to_pixels(court: np.ndarray, view: int = i) -> tuple[np.ndarray, np.ndarray]:
            pixels, front = project(views.take([view]), np.column_stack([court, np.zeros(len(court))]))
            return pixels[0] * zoom - 0.5, front[0]

        labels.append(draw_line_classes(np.zeros((round(views.size[1] * zoom), width), np.uint8), to_pixels, thickness))
    return labels
