"""Samples that the court line model learns from (#188), each made on the fly: a piece of the picture of a court, as it
is or from another place in the stands, most of the time with the floor of another hall."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling helpers, also when loaded by path

from court_floor import line_labels, paint_hall  # noqa: E402
from court_scene import degrade, join_views, raise_walls, random_camera, stand_people  # noqa: E402
from court_shots import Shot  # noqa: E402

from playreveal.court.court_lines import homography_projector, line_template  # noqa: E402
from playreveal.court.court_models import PAD_GREY  # noqa: E402

IGNORE = 255  # label of what the model is not asked about: what is there cannot be known
CROP = (544, 960)  # rows and columns of a sample, multiples of 32
_WIDEST = 2100  # px of the whole picture of which a sample is a piece, from as wide as the sample
_SIZE = (1920, 1088)  # of the pictures of the cameras that do not exist
_LEAST_COURT = 0.06  # share of the court lines that a sample shows
_TRIES = 30
_LEAST_CONTRAST = 2.0  # levels of 255 between a line and what is around it, both on average: less is lost in the noise
_AROUND = (31, 31)  # px
_POINTS = line_template(0.5)[0]

Sample = tuple[np.ndarray, np.ndarray, np.ndarray]  # picture, class of each pixel, and 255 where the floor is not seen


@dataclass(frozen=True)
class Maker:
    shots: tuple[Shot, ...]
    people: tuple[Path, ...]
    share_real: float = 0.4  # of the samples that keep the camera of their picture
    share_painted: float = 0.7  # of the samples that get another floor or more lines

    def make(self, shot: Shot, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """A picture (BGR) of `CROP` and the class of each pixel, or `IGNORE`."""
        for _ in range(_TRIES):
            sample = self._real(shot, rng) if rng.random() < self.share_real else self._virtual(shot, rng)
            if sample is not None:
                break
        else:
            raise ValueError(f"{shot.pictures[0].image} ({shot.hall}): no view of it shows enough of the court")
        image, labels, hidden = sample
        labels[hidden > 0] = IGNORE
        image = degrade(image, rng)
        labels[_lost(image, labels)] = IGNORE
        if rng.random() < 0.5:
            image, labels = image[:, ::-1], labels[:, ::-1]
        return np.ascontiguousarray(image), np.ascontiguousarray(labels)

    def _real(self, shot: Shot, rng: np.random.Generator) -> Sample | None:
        """A piece of one of the pictures, at any scale."""
        picture = shot.pictures[rng.integers(len(shot.pictures))]
        source = picture.read()
        window = _random_window(rng, source.shape[1::-1])
        to_image = window @ picture.to_image
        if not _shows_the_court(to_image):
            return None
        way = cv2.INTER_AREA if window[0, 0] < 1 else cv2.INTER_LINEAR
        image = cv2.warpPerspective(source, window, CROP[::-1], flags=way, borderValue=(PAD_GREY,) * 3)
        hidden = cv2.warpPerspective(picture.read_hidden(), window, CROP[::-1], flags=cv2.INTER_NEAREST, borderValue=255)
        if rng.random() < self.share_painted:
            image, _ = paint_hall(image, to_image, hidden, rng)
        return image, line_labels(to_image, CROP), hidden

    def _virtual(self, shot: Shot, rng: np.random.Generator) -> Sample | None:
        """The floor of the shot from a camera that was not there, with other people on it."""
        camera = random_camera(rng, _SIZE)
        window = _random_window(rng, _SIZE)
        to_image = window @ camera.floor()
        if not _shows_the_court(to_image):
            return None
        joined = join_views(shot, to_image, CROP)
        image = joined.floor
        walls = raise_walls(image, to_image, rng, self.shots)
        hidden = np.where(joined.unknown & ~walls, 255, 0).astype(np.uint8)
        repainted = False
        if rng.random() < self.share_painted:
            image, repainted = paint_hall(image, to_image, np.zeros(CROP, np.uint8), rng)
        if not repainted:  # the lines under those who were there are not seen
            hidden[joined.people & ~walls] = 255
        if self.people and rng.random() < 0.85:
            hidden |= stand_people(image, camera, window, self.people, rng)
        return image, line_labels(to_image, CROP), hidden


def _lost(image: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """The lines that nobody could tell from what is around them: to ask for them would teach to make lines up."""
    line, rest = (labels > 0) & (labels < IGNORE), labels == 0
    means = []
    for mask in (line.astype(np.float32), rest.astype(np.float32)):
        means.append(cv2.blur(image * mask[..., None], _AROUND) / np.maximum(cv2.blur(mask, _AROUND), 1e-6)[..., None])
    return np.asarray(line & (np.abs(means[0] - means[1]).max(axis=2) < _LEAST_CONTRAST))


def _random_window(rng: np.random.Generator, size: tuple[int, int]) -> np.ndarray:
    """From a picture of *size* to the piece of it, at some scale, that a sample shows."""
    zoom = np.exp(rng.uniform(np.log(CROP[1]), np.log(_WIDEST))) / size[0]
    x, y = rng.uniform(0, 1, 2) * (np.array(size) * zoom - CROP[::-1])
    return np.array([[zoom, 0, -x], [0, zoom, -y], [0, 0, 1.0]])


def _shows_the_court(to_image: np.ndarray) -> bool:
    pixels, front = homography_projector(to_image)(_POINTS)
    inside = front & (pixels >= 0).all(axis=1) & (pixels < CROP[::-1]).all(axis=1)
    return bool(inside.mean() >= _LEAST_COURT)
