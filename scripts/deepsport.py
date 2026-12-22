"""DeepSportRadar Basketball Instants (Kaggle): calibrated views of 15 French arenas (#170, #174).

Each instant is ``<arena>/<game>/<camera>_<timestamp>.json`` (the calibration: KK, R, T, kc, in cm,
z pointing down) next to ``..._0.png`` (the picture). The dataset measures y toward the camera; our
court has y = 15 m on the far side, so a point (x, y) of ours is (100 x, 100 (15 - y), 0) there.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from playreveal.court.court_lines import Projector  # noqa: E402

# Our court metres (x, y, 1) -> the dataset's floor plane (x, y, 1) in cm.
COURT_TO_WORLD_PLANE = np.array([[100.0, 0.0, 0.0], [0.0, -100.0, 1500.0], [0.0, 0.0, 1.0]])


@dataclass(frozen=True)
class DeepSportView:
    arena: str
    stem: str  # unique per picture: "<camera>_<timestamp>_v<view>"
    image_path: Path
    K: np.ndarray
    R: np.ndarray
    T: np.ndarray
    kc: np.ndarray
    size: tuple[int, int]  # (width, height)


def to_world(points_m: np.ndarray) -> np.ndarray:
    """Our court metres (N×2) -> the dataset's world points (N×3 cm, on the floor z = 0)."""
    plane = np.c_[points_m, np.ones(len(points_m))] @ COURT_TO_WORLD_PLANE.T
    return np.c_[plane[:, :2], np.zeros(len(points_m))]


def iter_views(root: Path) -> Iterator[DeepSportView]:
    """Every calibrated picture under `root`, arena by arena; instants without picture are skipped."""
    for arena_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for meta in sorted(arena_dir.glob("*/*.json")):
            image = meta.with_name(meta.stem + "_0.png")
            if not image.is_file():
                continue
            c = json.loads(meta.read_text(encoding="utf-8"))["calibration"]
            yield DeepSportView(
                arena=arena_dir.name,
                stem=f"{meta.stem}_v{c['view_index']}".replace(" ", "_"),
                image_path=image,
                K=np.array(c["KK"], float).reshape(3, 3),
                R=np.array(c["R"], float).reshape(3, 3),
                T=np.array(c["T"], float),
                kc=np.array(c["kc"], float),
                size=(int(c["img_width"]), int(c["img_height"])),
            )


def projector(view: DeepSportView, scale: float) -> Projector:
    """Court metres -> picture pixels (lens distortion included), scaled by `scale`."""
    import cv2  # noqa: PLC0415 (lazy)

    rvec, _ = cv2.Rodrigues(view.R)

    def project(points_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        world = to_world(points_m)
        in_front = (world @ view.R.T)[:, 2] + view.T[2] > 0
        px, _ = cv2.projectPoints(world, rvec, view.T, view.K, view.kc)
        return px.reshape(-1, 2) * scale, in_front

    return project


def plane_homography(view: DeepSportView) -> np.ndarray:
    """The dataset's floor plane (cm) -> undistorted picture pixels."""
    return view.K @ np.column_stack([view.R[:, 0], view.R[:, 1], view.T])
