"""A broadcast, for the tests of `playreveal.broadcast`: live play with its score bar, replays of it and wipes in between.

The hall and the camera are those of `camera_scene`; here ten people run about in it. Grey pictures of the analysis size.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import cache

import cv2
import numpy as np

from playreveal.camera.model import CameraViews, project
from tests.unit.camera_scene import POSITION, SIZE, look_at, pictures_of

FPS = 25.0
_HALL, _PEOPLE = 1, 10
_BAR, _CLOCK = (slice(316, 344), slice(200, 440)), (slice(316, 344), slice(296, 344))  # rows and columns

Pictures = Sequence[np.ndarray]


@cache
def play(seed: int, seconds: float = 8.0, *, pace: float = 1.0, fps: float = FPS, people: int = 0) -> tuple[np.ndarray, ...]:
    """A shot of play, each seed another one: everyone goes from end to end and the camera with them.

    With a *pace* near 0 they hardly move, as in a free throw, and the camera neither. Other *people* do something else,
    and the camera goes with them almost in the same way: within a metre and a half, and a zoom of 5 %.
    """
    rng = np.random.default_rng(seed)
    now = pace * np.arange(round(seconds * fps)) / fps
    middle = 14 + rng.uniform(6, 9) * np.sin(2 * np.pi * now / rng.uniform(9, 13) + rng.uniform(0, 6.28))
    rng = np.random.default_rng((seed, people))
    aside, zoom = rng.uniform(0.5, 1.5) * (people > 0), 1 + rng.uniform(0.02, 0.05) * (people > 0)
    ways = rng.uniform((1, 2, 0), (4, 5, 6.28), (2, _PEOPLE, 3))  # metres, seconds and phase, along and across the court
    along, across = (size * np.sin(2 * np.pi * now[:, None] / period + phase) for size, period, phase in np.moveaxis(ways, 2, 1))
    places = np.stack([middle[:, None] + along, 7.5 + 1.5 * across], axis=-1)
    views = CameraViews(np.stack([look_at(POSITION, (x + aside, 6.5, 0.5)) for x in middle]),
                        640 * zoom * (1.1 + 0.2 * np.sin(now / 2 + seed)), np.array(POSITION), 0.0, SIZE)
    shades = rng.integers(10, 245, _PEOPLE).tolist()
    return tuple(_with_people(picture, views.take([i]), places[i], shades)
                 for i, picture in enumerate(pictures_of(views, _HALL)))


def _with_people(picture: np.ndarray, view: CameraViews, places: np.ndarray, shades: list[int]) -> np.ndarray:
    ends = np.concatenate([np.column_stack([places, np.full(len(places), height)]) for height in (0.0, 1.95)])
    pixels = project(view, ends)[0][0]
    for (x, feet), (_, head), shade in zip(pixels[: len(places)], pixels[len(places) :], shades, strict=True):
        half = 0.2 * (feet - head)
        cv2.rectangle(picture, (round(x - half), round(head)), (round(x + half), round(feet)), shade, -1)
    return picture


def on_air(shot: Pictures, *, fps: float = FPS) -> list[np.ndarray]:
    """The shot as live play is shown: with the score bar, whose clock changes every second."""
    pictures = [picture.copy() for picture in shot]
    for i, picture in enumerate(pictures):
        picture[_BAR] = np.kron(np.indices((4, 34)).sum(axis=0) % 2, np.ones((7, 8)))[:28, :240] * 215 + 20
        picture[_CLOCK] = np.kron(np.random.default_rng(int(i / fps)).integers(0, 2, (4, 6)), np.ones((7, 8))) * 215 + 20
    return pictures


def again(shot: Pictures, speed: float = 0.7, seed: int = 0) -> list[np.ndarray]:
    """The replay of a shot, so many times as fast: without score bar, and with the noise of being compressed anew."""
    noise = np.random.default_rng(seed).normal(0, 3, (8, *shot[0].shape)).astype(np.int16)
    return [cv2.add(shot[int(at)].astype(np.int16), noise[i % 8], dtype=cv2.CV_8U)
            for i, at in enumerate(np.arange(0, len(shot), speed))]


def wipe(before: np.ndarray, after: np.ndarray, frames: int = 14) -> list[np.ndarray]:
    """The graphic that crosses the picture from one shot to the next."""
    along = np.linspace(0, 1, SIZE[0])[None, :]
    return [np.where(along < front - 0.6, after, np.where(along < front, 150, before)).astype(np.uint8)
            for front in np.linspace(0, 1.6, frames)]
