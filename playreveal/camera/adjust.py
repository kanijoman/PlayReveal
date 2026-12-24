"""Fitting the camera to everything seen at once: one Levenberg-Marquardt over every view (#187).

What is known comes as pieces of evidence (links between frames, court lines, priors), each of them on a
few of the unknowns: `VIEW_UNKNOWNS` per view and `SHARED_UNKNOWNS` for all, in the order that
`CameraViews.moved` takes them. The same solver builds the map of the keyframes, fits the camera to the
court and places a new frame: what changes is the evidence and which unknowns are free.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from playreveal.camera.model import SHARED_UNKNOWNS, VIEW_UNKNOWNS, CameraViews
from playreveal.config import CameraConfig

_FIRST_DAMPING = 1e-3
_DAMPING_UP, _DAMPING_DOWN = 6.0, 4.0
_TRIES = 7  # of a shorter step before giving up
_FLOOR = 1e-9  # on the diagonal: an unknown nothing speaks of stays where it is


@dataclass(frozen=True)
class Equations:
    """Normal equations of m pieces of evidence, each on q of the unknowns."""

    unknowns: np.ndarray  # m x q, their numbers
    matrix: np.ndarray  # m x q x q
    slope: np.ndarray  # m x q, half the derivative of the cost


class Evidence(Protocol):
    def cost(self, views: CameraViews) -> float: ...

    def equations(self, views: CameraViews) -> Equations: ...


def unknowns_of(rows: np.ndarray, count: int) -> np.ndarray:
    """Numbers (m x 8) of the unknowns of the view of each of the m *rows* and of the shared ones, of *count* views."""
    own = np.asarray(rows)[:, None] * VIEW_UNKNOWNS + np.arange(VIEW_UNKNOWNS)
    shared = np.tile(count * VIEW_UNKNOWNS + np.arange(SHARED_UNKNOWNS), (len(own), 1))
    return np.concatenate([own, shared], axis=1)


def least_squares(unknowns: np.ndarray, jacobian: np.ndarray, residual: np.ndarray, weight: np.ndarray) -> Equations:
    """Equations of m pieces with r weighted residuals each (*jacobian* m x r x q, the others m x r)."""
    weighted = (jacobian * weight[..., None]).transpose(0, 2, 1)
    return Equations(unknowns, weighted @ jacobian, (weighted @ residual[..., None])[..., 0])


def free_unknowns(
    count: int, *, fixed_rotation: int | None = None, position: bool = False, lens: bool = False
) -> np.ndarray:
    """Which unknowns of *count* views may move: focals and rotations (but that of one view), the rest if asked."""
    free = np.ones(VIEW_UNKNOWNS * count + SHARED_UNKNOWNS, bool)
    if fixed_rotation is not None:
        free[VIEW_UNKNOWNS * fixed_rotation :][: VIEW_UNKNOWNS - 1] = False
    free[-SHARED_UNKNOWNS:-1], free[-1] = position, lens
    return free


@dataclass(frozen=True)
class UsualLens:
    """A lens hardly bends the picture unless the rest of the evidence says so."""

    spread: float

    def cost(self, views: CameraViews) -> float:
        return (views.lens / self.spread) ** 2

    def equations(self, views: CameraViews) -> Equations:
        last = VIEW_UNKNOWNS * len(views) + SHARED_UNKNOWNS - 1
        return Equations(np.array([[last]]), np.full((1, 1, 1), self.spread**-2), np.array([[views.lens / self.spread**2]]))


def adjust(views: CameraViews, evidence: Sequence[Evidence], free: np.ndarray, cfg: CameraConfig) -> CameraViews:
    """The camera that agrees best with *evidence*, downhill from *views*; only the *free* unknowns move."""
    cost, damping = sum(e.cost(views) for e in evidence), _FIRST_DAMPING
    for _ in range(cfg.max_steps):
        matrix, slope = _normal_equations(evidence, views, free)
        for _ in range(_TRIES):
            step = np.zeros(len(free))
            step[free] = -np.linalg.solve(matrix + np.diag(damping * matrix.diagonal() + _FLOOR), slope)
            candidate = views.moved(step)
            candidate_cost = sum(e.cost(candidate) for e in evidence)
            if candidate_cost < cost:
                break
            damping *= _DAMPING_UP
        else:
            break
        gain = (cost - candidate_cost) / cost
        views, cost, damping = candidate, candidate_cost, damping / _DAMPING_DOWN
        if gain < cfg.min_gain:
            break
    return views


def _normal_equations(evidence: Sequence[Evidence], views: CameraViews, free: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The equations of all the evidence added up, for the free unknowns only."""
    size = len(free)
    matrix, slope = np.zeros(size * size), np.zeros(size)
    for part in (e.equations(views) for e in evidence):
        cells = part.unknowns[:, :, None] * size + part.unknowns[:, None, :]
        matrix += np.bincount(cells.ravel(), part.matrix.ravel(), size * size)
        slope += np.bincount(part.unknowns.ravel(), part.slope.ravel(), size)
    return matrix.reshape(size, size)[np.ix_(free, free)], slope[free]
