"""The pictures that the court line model learns from (#188), in one format whatever they come from.

Each is as a camera without lens would take it, with the homography of its floor and what hides it:

    <folder>/<hall>/<name>.jpg          the picture
    <folder>/<hall>/<name>.hidden.png   255 where people, graphics or the end of the picture hide the floor
    <folder>/<hall>/<name>.json         court_to_image (metres -> pixels as OpenCV numbers them) and instant
    <folder>/people/*.png               people cut out (BGRA), to stand on other floors

The pictures of one instant, taken by several cameras of a hall, make one shot.
"""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Collection
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from playreveal.evaluation.atomic import write_text_atomic  # noqa: E402

PEOPLE = "people"
_HIDDEN = ".hidden.png"
_JPEG_QUALITY = 95
_IN_MEMORY = 24  # pictures, per process: a batch takes several samples of each


@dataclass(frozen=True)
class Picture:
    image: Path
    to_image: np.ndarray  # positive depth for what it sees

    def read(self) -> np.ndarray:
        return _read(self.image, cv2.IMREAD_COLOR)

    def read_hidden(self) -> np.ndarray:
        return _read(self.image.with_suffix(_HIDDEN), cv2.IMREAD_GRAYSCALE)


@dataclass(frozen=True)
class Shot:
    """What a sample is made of: the pictures of one instant."""

    hall: str
    pictures: tuple[Picture, ...]


@lru_cache(maxsize=2 * _IN_MEMORY)
def _read(path: Path, flags: int) -> np.ndarray:
    picture = cv2.imdecode(np.fromfile(path, np.uint8), flags)
    picture.setflags(write=False)  # it is shared
    return np.asarray(picture)


def has_picture(folder: Path, hall: str, name: str) -> bool:
    """Whether a picture is there, whole: its description is the last thing written."""
    return (folder / hall / f"{name}.json").is_file()


def save_picture(
    folder: Path, hall: str, name: str, image: np.ndarray, hidden: np.ndarray, to_image: np.ndarray, *, instant: str | None = None
) -> None:
    """Add a picture to a folder. Without *instant* it is a shot of its own."""
    target = folder / hall
    target.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, _JPEG_QUALITY])[1].tofile(target / f"{name}.jpg")
    cv2.imencode(".png", hidden)[1].tofile(target / f"{name}{_HIDDEN}")
    meta = {"court_to_image": np.asarray(to_image, float).tolist(), "instant": instant or name}
    write_text_atomic(target / f"{name}.json", json.dumps(meta))  # `has_picture` goes by it


def remove_pictures(folder: Path, hall: str, clip: str) -> int:
    """Take away the pictures of a clip, named <clip>_<frame>, and say how many there were."""
    own = [meta for meta in (folder / hall).glob("*.json") if re.fullmatch(rf"{re.escape(clip)}_\d+", meta.stem)]
    for meta in own:
        for path in (meta, meta.with_suffix(".jpg"), meta.with_suffix(_HIDDEN)):  # without the first it is no picture
            path.unlink(missing_ok=True)
    return len(own)


def load_shots(folder: Path) -> list[Shot]:
    """Every shot of a folder, hall by hall."""
    shots: dict[tuple[str, str], list[Picture]] = {}
    for meta in sorted(folder.glob("*/*.json")):
        data = json.loads(meta.read_text(encoding="utf-8"))
        picture = Picture(meta.with_suffix(".jpg"), np.array(data["court_to_image"], float))
        shots.setdefault((meta.parent.name, data["instant"]), []).append(picture)
    return [Shot(hall, tuple(pictures)) for (hall, _), pictures in shots.items()]


def load_people(folder: Path, held_out: Collection[str] = ()) -> list[Path]:
    """The people cut out, but those of the halls *held_out*: each is named <hall>_<picture>_<person>."""
    others = tuple(f"{hall}_" for hall in held_out)
    return [path for path in sorted((folder / PEOPLE).glob("*.png")) if not path.name.startswith(others)]
