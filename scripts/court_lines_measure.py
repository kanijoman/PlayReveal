"""How well a model sees the court lines of a hall (#188): against the pictures of scripts/court_shots.py, whose
homography says where the lines are."""

from __future__ import annotations

import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling helpers, also when loaded by path

from court_shots import Picture, Shot  # noqa: E402

from playreveal.camera.model import PIXEL_MIDDLE  # noqa: E402
from playreveal.court.court_lines import LINE_CLASSES, homography_projector, line_polylines  # noqa: E402

_STEP_M = 0.1
_NEAR_PX, _RIGHT_PX = 4, 8  # from a true line to a mark that finds it, and from a mark to the line that it is


class LineModel(Protocol):
    def labels(self, bgr: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class Score:
    hits: int  # points of the lines with a mark of their class
    seen: int  # points of the lines in view
    good: int  # pixels marked next to a line of their class
    marked: int  # pixels marked

    def __add__(self, other: Score) -> Score:
        return Score(self.hits + other.hits, self.seen + other.seen, self.good + other.good, self.marked + other.marked)

    @property
    def found(self) -> float:
        """Share of the lines in view that the model sees."""
        return self.hits / max(1, self.seen)

    @property
    def right(self) -> float:
        """Share of what the model sees that is there."""
        return self.good / max(1, self.marked)


def compare(labels: np.ndarray, to_image: np.ndarray, hidden: np.ndarray) -> Score:
    """The *labels* of a picture against its lines; nothing is asked about what is *hidden* (255)."""
    score, visible = Score(0, 0, 0, 0), hidden == 0
    for cls in range(1, len(LINE_CLASSES)):
        points = np.concatenate([line for c, line in line_polylines(_STEP_M) if c == cls])
        pixels, front = homography_projector(to_image)(points)
        inside = front & (pixels > -0.5).all(axis=1) & (pixels < np.array(labels.shape[::-1]) - 0.5).all(axis=1)
        column, row = np.round(pixels[inside]).astype(int).T
        truth = np.zeros(labels.shape, np.uint8)
        truth[row, column] = 1
        asked, marked = visible[row, column], (labels == cls) & visible
        score += Score(int((_grown(labels == cls, _NEAR_PX)[row, column] & asked).sum()), int(asked.sum()),
                       int((marked & _grown(truth, _RIGHT_PX)).sum()), int(marked.sum()))
    return score


def _grown(mask: np.ndarray, reach: int) -> np.ndarray:
    side = 2 * reach + 1
    return np.asarray(cv2.dilate(mask.astype(np.uint8), np.ones((side, side), np.uint8)) > 0)


def measure_halls(model: LineModel, shots: Iterable[Shot]) -> dict[str, Score]:
    """The score of the model in each hall, over all the pictures of its *shots*."""
    scores: dict[str, Score] = {}
    for shot in shots:
        for picture in shot.pictures:
            scores[shot.hall] = scores.get(shot.hall, Score(0, 0, 0, 0)) + _score_of(model, picture)
    return scores


def _score_of(model: LineModel, picture: Picture) -> Score:
    labels, image = model.labels(picture.read()), picture.read()
    zoom, middle = labels.shape[1] / image.shape[1], PIXEL_MIDDLE
    to_labels = np.array([[zoom, 0, (zoom - 1) * middle], [0, zoom, (zoom - 1) * middle], [0, 0, 1.0]]) @ picture.to_image
    hidden = cv2.resize(picture.read_hidden(), labels.shape[::-1], interpolation=cv2.INTER_NEAREST)
    return compare(labels, to_labels, hidden)
