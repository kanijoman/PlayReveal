"""DeepSportRadar Basketball Instants (Kaggle): calibrated views of 15 French arenas (#170, #174).

Each instant is ``<arena>/<game>/<camera>_<timestamp>.json`` (the calibration: KK, R, T, kc, in cm,
z pointing down) next to ``..._0.png`` (the picture). The dataset measures y toward the camera; our
court has y = 15 m on the far side, so a point (x, y) of ours is (100 x, 100 (15 - y), 0) there.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_CM_PER_M = 100.0
# Our court metres (x, y, 1) -> the dataset's floor plane (x, y, 1) in cm.
COURT_TO_WORLD_PLANE = np.array([[100.0, 0.0, 0.0], [0.0, -100.0, 1500.0], [0.0, 0.0, 1.0]])


@dataclass(frozen=True)
class DeepSportView:
    arena: str
    instant: str  # "<game>_<timestamp>": the cameras of the arena take their pictures at once
    camera: str
    image_path: Path
    K: np.ndarray
    R: np.ndarray
    T: np.ndarray
    kc: np.ndarray
    size: tuple[int, int]  # (width, height)

    @property
    def people_path(self) -> Path:
        """Who is each pixel (1000-3000: a person on the court); not every picture has it."""
        return self.image_path.with_name(self.image_path.name.replace("_0.png", "_humans.png"))

    def court_to_image(self) -> np.ndarray:
        """Our court metres -> the pixels of the picture once its lens is taken out, with the depth in metres."""
        plane = self.K @ np.column_stack([self.R[:, 0], self.R[:, 1], self.T])
        return np.asarray(plane @ COURT_TO_WORLD_PLANE / _CM_PER_M)


def iter_views(root: Path) -> Iterator[DeepSportView]:
    """Every calibrated picture under `root`, arena by arena; instants without picture are skipped."""
    for arena_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for meta in sorted(arena_dir.glob("*/*.json")):
            image = meta.with_name(meta.stem + "_0.png")
            if not image.is_file():
                continue
            c = json.loads(meta.read_text(encoding="utf-8"))["calibration"]
            camera, _, moment = meta.stem.partition("_")
            yield DeepSportView(
                arena=arena_dir.name,
                instant=f"{meta.parent.name}_{moment}",
                camera=camera,
                image_path=image,
                K=np.array(c["KK"], float).reshape(3, 3),
                R=np.array(c["R"], float).reshape(3, 3),
                T=np.array(c["T"], float),
                kc=np.array(c["kc"], float),
                size=(int(c["img_width"]), int(c["img_height"])),
            )

