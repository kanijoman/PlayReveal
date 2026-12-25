"""Paint the floor of another hall in the picture of a court (#188): what a model of the court lines has to learn is
which of all the lines of a municipal hall are ours, and no set of pictures has enough halls for that.

The homography of the picture (court metres -> pixels, as OpenCV numbers them) says where to paint, and the mask of the
people what is in front. The light of the old floor stays: only its colour and its lines are of somewhere else.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling helpers, also when loaded by path

from court_markings import Line, old_basketball, other_courts, placed, small_marks  # noqa: E402

from playreveal.court.court_lines import LINE_CLASSES, arc, line_polylines, segment  # noqa: E402
from playreveal.court.models import COURT_LENGTH_M, COURT_WIDTH_M, LINE_WIDTH_M  # noqa: E402

_LABEL_THICKNESS = 3  # as OpenCV counts it, which is 5 px: from afar a line is thinner, too little to learn from
_PAINTS = {  # BGR
    "white": (240, 240, 240), "yellow": (40, 210, 240), "black": (30, 30, 30), "red": (40, 40, 200), "blue": (190, 90, 30),
    "green": (70, 130, 30), "orange": (30, 120, 235), "purple": (120, 30, 90), "sky": (220, 170, 90), "brown": (40, 60, 90),
}
_OURS = ["white"] * 8 + ["yellow"] * 3 + ["black"] * 2 + ["red", "blue", "green", "orange"]
_OTHERS = [*["blue", "green", "red", "black", "yellow", "white"] * 3, "orange", "purple", "sky", "brown", "brown"]
_COURT = [(0.0, 0.0), (COURT_LENGTH_M, 0.0), (COURT_LENGTH_M, COURT_WIDTH_M), (0.0, COURT_WIDTH_M)]
_TEMPLATE = line_polylines(0.05)
_PARTS = (  # of our court, by the classes of their lines, and how often a hall paints them in a colour of their own
    (("three_point",), 0.35), (("key", "free_throw_circle"), 0.15), (("halfway", "centre_circle"), 0.1), (("sideline", "baseline"), 0.25),
)
_CLASSES = [([LINE_CLASSES.index(name) for name in names], often) for names, often in _PARTS]
_LEAST_DIFFERENCE = 40  # between the paint of our lines and a new floor, in one channel at least
_CONTRAST = (10.0, 150.0)  # that worn paint keeps, as many halls faint as bright: in the bench it goes from 2 to 140 once filmed
_SUBPIXEL = 4  # fractional bits of what OpenCV draws
_PLANKS_PX_PER_M, _HALL_M, _HALL_CORNER_M = 24, (44, 24), (-8.0, -4.5)


class Paint(NamedTuple):
    colour: np.ndarray  # BGR
    strength: float  # 1 when it is new; the more it wears off, the more the floor is seen


def _colour(rng: np.random.Generator, names: Sequence[str]) -> np.ndarray:
    base = np.array(_PAINTS[names[rng.integers(len(names))]], np.float32)
    return np.asarray((base * rng.uniform(0.75, 1.1) + rng.normal(0, 12, 3)).clip(0, 255), np.float32)


def our_paints(rng: np.random.Generator, over: np.ndarray | None = None) -> list[Paint]:
    """The paint of each class of our lines: that of the first (no line) in all of them, but for some parts. On a floor of
    a given colour (*over*) they are as faint as those of any hall, though none is impossible to see."""
    paints = [_our_paint(rng, _OURS, over)] * len(LINE_CLASSES)
    for classes, often in _CLASSES:
        if rng.random() < often:
            own = _our_paint(rng, _OURS if rng.random() < 0.5 else _OTHERS, over)
            paints = [own if cls in classes else paint for cls, paint in enumerate(paints)]
    return paints


def _our_paint(rng: np.random.Generator, names: Sequence[str], floor: np.ndarray | None) -> Paint:
    colour = _colour(rng, names)
    if floor is None:
        return Paint(colour, rng.uniform(0.35, 1))
    while (difference := float(np.abs(colour - floor).max())) < _LEAST_DIFFERENCE:
        colour = _colour(rng, names)
    return Paint(colour, min(1.0, float(np.exp(rng.uniform(*np.log(_CONTRAST)))) / difference))


def _pixels(to_image: np.ndarray, points: np.ndarray, reach: float) -> tuple[np.ndarray, np.ndarray]:
    """Where the points are seen, and which are in front of the camera and not absurdly far outside."""
    q = np.c_[points, np.ones(len(points))] @ to_image.T
    front = q[:, 2] > 1e-6
    pixels = q[:, :2] / np.where(front, q[:, 2], 1.0)[:, None]
    return pixels, front & (np.abs(pixels) < reach).all(axis=1)


def _fixed(pixels: np.ndarray) -> list[np.ndarray]:
    return [np.round(pixels * 2**_SUBPIXEL).astype(np.int32)]


def _stroke(canvas: np.ndarray, to_image: np.ndarray, line: Line, width: float, label: int = 0) -> None:
    """One line, *width* metres wide, on a canvas of one channel: smooth paint (255) or, if given, the pixels of a *label*."""
    along = np.gradient(line, axis=0)
    aside = np.column_stack([-along[:, 1], along[:, 0]]) / np.linalg.norm(along, axis=1, keepdims=True).clip(1e-9) * width / 2
    (left, seen_left), (right, seen_right) = (_pixels(to_image, line + s * aside, 4 * max(canvas.shape)) for s in (1, -1))
    seen = seen_left & seen_right
    for run in np.split(np.arange(len(line)), np.flatnonzero(np.diff(seen.astype(int))) + 1):
        if len(run) < 2 or not seen[run[0]]:
            continue
        ring = np.concatenate([left[run], right[run][::-1]])
        cv2.fillPoly(canvas, _fixed(ring), label or 255, cv2.LINE_8 if label else cv2.LINE_AA, _SUBPIXEL)
        if label:
            middle = _fixed((left[run] + right[run]) / 2)
            cv2.polylines(canvas, middle, False, label, _LABEL_THICKNESS, cv2.LINE_8, _SUBPIXEL)


def area_mask(shape: tuple[int, int], to_image: np.ndarray, ring: Sequence[tuple[float, float]], value: int = 255) -> np.ndarray:
    """Mask of the part of the floor inside a ring of points."""
    mask = np.zeros(shape, np.uint8)
    edge = np.concatenate([segment(a, b, 0.1) for a, b in zip(ring, [*ring[1:], ring[0]], strict=True)])
    pixels, seen = _pixels(to_image, edge, 6 * max(shape))
    if seen.sum() > 2:
        cv2.fillPoly(mask, _fixed(pixels[seen]), value, cv2.LINE_AA, _SUBPIXEL)
    return mask


@dataclass
class Floor:
    """A picture whose floor is being painted, in place."""

    image: np.ndarray  # BGR, float32
    to_image: np.ndarray
    people: np.ndarray  # 255 where somebody is in front of the floor
    light: np.ndarray = field(init=False)  # how bright the floor is at each pixel, about 1

    def __post_init__(self) -> None:
        shape, grey = self.people.shape, self.image.mean(axis=2)
        small = cv2.resize(grey, None, fx=0.125, fy=0.125, interpolation=cv2.INTER_AREA)
        soft = cv2.resize(cv2.GaussianBlur(small, (0, 0), 5 * shape[1] / 960), shape[::-1], interpolation=cv2.INTER_LINEAR)
        court = soft[area_mask(shape, self.to_image, _COURT) > 0]
        self.light = (soft / max(float(np.median(court if len(court) else soft)), 1.0)).clip(0.4, 1.8)

    def cover(self, strength: np.ndarray, paint: np.ndarray) -> None:
        """Lay *paint* (a colour, or a picture of them) as strongly as each pixel of *strength* says (0-255)."""
        at = np.flatnonzero((strength > 0) & (self.people == 0))
        share = (strength.ravel()[at] / np.float32(255))[:, None]
        ink = paint.reshape(-1, 3)[at] if paint.ndim == 3 else paint
        flat = self.image.reshape(-1, 3)
        flat[at] = flat[at] * (1 - share) + np.minimum(ink * self.light.ravel()[at][:, None], 255) * share

    def draw(self, lines: Sequence[Line], paint: Paint, width: float) -> None:
        mask = np.zeros(self.people.shape, np.uint8)
        for line in lines:
            _stroke(mask, self.to_image, line, width)
        self.cover((mask * paint.strength).astype(np.uint8), paint.colour)


def _planks(rng: np.random.Generator, to_image: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """The grain of a wooden floor as a factor about 1: boards along the court or across it, or none."""
    if rng.random() < 0.3:
        return np.ones(shape, np.float32)
    scale, along = _PLANKS_PX_PER_M, rng.random() < 0.7
    wide, long = max(1, round(rng.uniform(0.06, 0.2) * scale)), round(rng.uniform(0.6, 2.5) * scale)
    columns, rows = (side * scale for side in (_HALL_M if along else _HALL_M[::-1]))
    boards = rng.normal(1, rng.uniform(0.01, 0.07), (rows // wide + 1, columns // long + 2)).astype(np.float32)
    hall = np.repeat(np.repeat(boards, wide, 0), long, 1)[:rows, :columns]
    to_metres = np.array([[1 / scale, 0, _HALL_CORNER_M[0]], [0, 1 / scale, _HALL_CORNER_M[1]], [0, 0, 1.0]])
    return cv2.warpPerspective(np.ascontiguousarray(hall if along else hall.T), to_image @ to_metres, shape[::-1],
                               flags=cv2.INTER_LINEAR, borderValue=1.0)


def lay_floor(floor: Floor, rng: np.random.Generator) -> np.ndarray:
    """A new floor over the painted one, wood most of the time and any colour otherwise, which it returns."""
    low, high = ((9, 35, 120), (24, 150, 235)) if rng.random() < 0.75 else ((0, 40, 70), (180, 200, 210))
    colour = cv2.cvtColor(np.uint8([[rng.uniform(low, high)]]), cv2.COLOR_HSV2BGR)[0, 0].astype(np.float32)
    x, near, far = rng.uniform((1.0, 0.6, 0.6), (3.5, 2.5, 2.5))
    ring = [(-x, -near), (COURT_LENGTH_M + x, -near), (COURT_LENGTH_M + x, COURT_WIDTH_M + far), (-x, COURT_WIDTH_M + far)]
    shape = floor.people.shape
    floor.cover(area_mask(shape, floor.to_image, ring), colour * _planks(rng, floor.to_image, shape)[..., None])
    return np.asarray(colour)


def _fill_areas(floor: Floor, rng: np.random.Generator, ours: Sequence[Paint]) -> None:
    """Painted keys, centre circle or surroundings, these often in the colour of our boundary: then it is only their edge."""
    shape, rings = floor.people.shape, []
    if rng.random() < 0.35:
        rings += [[(x, 5.05), (x + s * 5.8, 5.05), (x + s * 5.8, 9.95), (x, 9.95)] for x, s in ((0.0, 1), (COURT_LENGTH_M, -1))]
    if rng.random() < 0.3:
        rings.append([tuple(p) for p in arc((14.0, 7.5), 1.8, 0.0, 6.2, 0.4)])
    paint = Paint(_colour(rng, _OTHERS), rng.uniform(0.6, 1))
    for ring in rings:
        floor.cover(area_mask(shape, floor.to_image, ring, int(255 * paint.strength)), paint.colour)
    if rng.random() < 0.3:
        band = float(rng.choice([0.05, 0.1, 0.3, 1.0, 2.0]) * rng.uniform(0.8, 1.3))
        around = [(x + band * np.sign(x - 1), y + band * np.sign(y - 1)) for x, y in _COURT]
        paint = ours[LINE_CLASSES.index("sideline")] if rng.random() < 0.4 else Paint(_colour(rng, _OTHERS), 1.0)
        outer, inner = (area_mask(shape, floor.to_image, ring, int(255 * paint.strength)) for ring in (around, _COURT))
        floor.cover(cv2.subtract(outer, inner), paint.colour)


def _paint_other_sports(floor: Floor, rng: np.random.Generator, ours: Sequence[Paint], plain: bool) -> None:
    """The other courts, each in its colour, and the old lines of ours, often in today's (*ours*) and about as worn."""
    for lines in other_courts(rng) if rng.random() < 0.85 else []:
        floor.draw(lines, Paint(_colour(rng, _OTHERS), rng.uniform(0.35, 1)), rng.uniform(0.04, 0.08))
    for often, marks in ((0.45, old_basketball), (0.7, small_marks)):
        if rng.random() < often * (1.0 if plain else 0.5):
            same = Paint(ours[0].colour, min(1.0, ours[0].strength * rng.uniform(0.6, 1.3)))
            paint = same if rng.random() < 0.6 else Paint(_colour(rng, _OTHERS), rng.uniform(0.35, 1))
            floor.draw(placed(marks(rng), (0, 0), across=False), paint, rng.uniform(0.04, 0.06))


def paint_our_court(floor: Floor, rng: np.random.Generator, ours: Sequence[Paint], plain: bool) -> None:
    """Over the lines of the picture they are wider, to hide them."""
    width = rng.uniform(0.045, 0.06) if plain else rng.uniform(0.055, 0.08)
    for classes, _ in _CLASSES:
        floor.draw([line for cls, line in _TEMPLATE if cls in classes], ours[classes[0]], width)


def paint_hall(
    image: np.ndarray, to_image: np.ndarray, people: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, bool]:
    """The picture (BGR) with the floor of another hall, a new one or its own with more lines on it, and whether the
    lines of our court were painted too."""
    floor = Floor(image.astype(np.float32), to_image, people)
    plain = rng.random() < 0.5
    ours = our_paints(rng, over=lay_floor(floor, rng) if plain else None)
    if plain:
        _fill_areas(floor, rng, ours)
    steps, repainted = [_paint_other_sports], plain or rng.random() < 0.5
    if repainted:
        steps.insert(1 if rng.random() < 0.8 else 0, paint_our_court)  # last most of the time: over the others
    for paint in steps:
        paint(floor, rng, ours, plain)
    return floor.image.clip(0, 255).astype(np.uint8), repainted


def line_labels(to_image: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """The class (`LINE_CLASSES`) of each pixel of a picture: lines as wide as they are painted, or 5 px."""
    labels = np.zeros(shape, np.uint8)
    for cls, line in _TEMPLATE:
        _stroke(labels, to_image, line, LINE_WIDTH_M, label=cls)
    return labels
