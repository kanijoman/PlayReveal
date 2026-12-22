"""Synthetic camera poses for a calibrated court picture (#170, #174).

The court is a plane: a random virtual camera (moved, raised, aimed and zoomed differently) sees it
through a homography of the original view, so the picture can be re-rendered from that camera with
exact labels. Players and stands are flattened onto the floor, which the models learn to ignore; it
is what lets them work from camera positions no arena of the dataset has (each arena films from its
own spot).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from deepsport import COURT_TO_WORLD_PLANE, DeepSportView, plane_homography  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from playreveal.court.landmarks import COURT_LANDMARKS  # noqa: E402

# Ranges of the virtual camera, relative to the real one (cm, degrees; world z points down).
SHIFT_CM = 900.0
HEIGHT_FACTOR = (0.5, 1.5)
MIN_HEIGHT_CM = 250.0
AIM_SHIFT_CM = (500.0, 350.0)
ROLL_DEG = 8.0
FOV_DEG = (22.0, 75.0)
MIN_DOWNWARD = 0.12  # sine of the angle below the horizon: grazing views are left out
MIN_VISIBLE_LANDMARKS = 5
MAX_TRIES = 60

_LANDMARKS = np.array([[lm.x_m, lm.y_m] for lm in COURT_LANDMARKS])


@dataclass(frozen=True)
class SyntheticView:
    warp: np.ndarray  # undistorted source pixels -> virtual pixels
    court_to_image: np.ndarray  # our court metres -> virtual pixels
    camera_height_cm: float
    visible_landmarks: int


def look_at(centre: np.ndarray, target: np.ndarray, roll_rad: float) -> np.ndarray:
    """Rotation (world -> camera) of a camera at `centre` looking at `target`, rolled by `roll_rad`."""
    forward = (target - centre) / np.linalg.norm(target - centre)
    right = np.cross(forward, np.array([0.0, 0.0, -1.0]))
    right /= np.linalg.norm(right)
    rotation = np.stack([right, np.cross(forward, right), forward])
    c, s = np.cos(roll_rad), np.sin(roll_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ rotation


def in_picture(court_to_image: np.ndarray, size: tuple[int, int], points_m: np.ndarray = _LANDMARKS) -> np.ndarray:
    """Which court points a homography puts in front of the camera and inside a picture of `size`."""
    q = np.c_[points_m, np.ones(len(points_m))] @ court_to_image.T
    px = q[:, :2] / q[:, 2:3]
    return (q[:, 2] > 0) & (px[:, 0] >= 0) & (px[:, 0] < size[0]) & (px[:, 1] >= 0) & (px[:, 1] < size[1])


def _aim_point(view: DeepSportView) -> tuple[np.ndarray, np.ndarray] | None:
    """Camera centre and the floor point at the centre of the picture, in world cm."""
    centre = -view.R.T @ view.T
    ray = view.R[2]
    if ray[2] <= 1e-6:
        return None
    return centre, centre + (-centre[2] / ray[2]) * ray


def _candidate(view: DeepSportView, rng: np.random.Generator, out_size: tuple[int, int],
               centre: np.ndarray, aim: np.ndarray) -> SyntheticView | None:
    camera = centre + np.array([rng.uniform(-SHIFT_CM, SHIFT_CM), rng.uniform(-SHIFT_CM, SHIFT_CM), 0.0])
    camera[2] = centre[2] * rng.uniform(*HEIGHT_FACTOR)
    target = aim + np.array([rng.uniform(-AIM_SHIFT_CM[0], AIM_SHIFT_CM[0]), rng.uniform(-AIM_SHIFT_CM[1], AIM_SHIFT_CM[1]), 0.0])
    if -camera[2] < MIN_HEIGHT_CM or (target - camera)[2] / np.linalg.norm(target - camera) < MIN_DOWNWARD:
        return None
    rotation = look_at(camera, target, np.deg2rad(rng.uniform(-ROLL_DEG, ROLL_DEG)))
    focal = (out_size[0] / 2) / np.tan(np.deg2rad(rng.uniform(*FOV_DEG)) / 2)
    intrinsics = np.array([[focal, 0.0, out_size[0] / 2], [0.0, focal, out_size[1] / 2], [0.0, 0.0, 1.0]])
    plane = intrinsics @ np.column_stack([rotation[:, 0], rotation[:, 1], -rotation @ camera])
    source = plane_homography(view)
    court_to_image = plane @ COURT_TO_WORLD_PLANE
    visible = in_picture(court_to_image, out_size) & in_picture(source @ COURT_TO_WORLD_PLANE, view.size)
    if visible.sum() < MIN_VISIBLE_LANDMARKS:
        return None
    return SyntheticView(warp=plane @ np.linalg.inv(source), court_to_image=court_to_image,
                         camera_height_cm=float(-camera[2]), visible_landmarks=int(visible.sum()))


def random_view(view: DeepSportView, rng: np.random.Generator, out_size: tuple[int, int]) -> SyntheticView | None:
    """A virtual camera that sees enough of the court, or None after MAX_TRIES draws."""
    aimed = _aim_point(view)
    if aimed is None:
        return None
    for _ in range(MAX_TRIES):
        candidate = _candidate(view, rng, out_size, *aimed)
        if candidate is not None:
            return candidate
    return None
