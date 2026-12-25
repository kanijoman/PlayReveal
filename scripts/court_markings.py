"""What else is painted on the floor of a municipal hall (#188): the courts of other sports, the basketball lines of
before 2010 and the marks of today's that the template leaves out.

The court line model must not take any of them for ours, and it only learns so if it sees them: the halls it was first
trained with have none. A sport is drawn about its own centre, x along its long side; `placed` takes it to the hall.
Metres, in the axes of the basketball court; what a hall has is drawn at random from *rng*.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from playreveal.court.court_lines import arc, line_polylines, segment  # noqa: E402
from playreveal.court.models import COURT_LENGTH_M, COURT_WIDTH_M, HOOP_CENTRE_M  # noqa: E402

Line = np.ndarray  # N x 2, one point every STEP_M
STEP_M = 0.1
_CENTRE = np.array([COURT_LENGTH_M, COURT_WIDTH_M]) / 2
_END, _HOOP = -COURT_LENGTH_M / 2, -COURT_LENGTH_M / 2 + HOOP_CENTRE_M  # of our court, from its centre
_OLD_FREE_THROW = _END + 5.8


def _line(a: tuple[float, float], b: tuple[float, float]) -> Line:
    return segment(a, b, STEP_M)


def _curve(centre: tuple[float, float], radius: float, start: float, end: float) -> Line:
    """An arc between two angles in degrees."""
    return arc(centre, radius, *np.radians([start, end]), STEP_M)


def _rectangle(length: float, width: float) -> list[Line]:
    corners = [(-length / 2, -width / 2), (length / 2, -width / 2), (length / 2, width / 2), (-length / 2, width / 2)]
    return [_line(a, b) for a, b in zip(corners, corners[1:] + corners[:1], strict=True)]


def _dashed(line: Line, on: float, off: float) -> list[Line]:
    along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
    painted = along % (on + off) < on
    runs = np.split(np.arange(len(line)), np.flatnonzero(np.diff(painted.astype(int))) + 1)
    return [line[run] for run in runs if painted[run[0]] and len(run) > 1]


def _both_ends(left: list[Line]) -> list[Line]:
    return left + [line * [-1, 1] for line in left]


def _goal_area(radius: float) -> Line:
    """The line at *radius* from the posts, 3 m apart, of a goal at the left end of a court of 40 x 20 m."""
    line = np.concatenate([_curve((-20, 1.5), radius, 90, 0), _line((-20 + radius, 1.5), (-20 + radius, -1.5)),
                           _curve((-20, -1.5), radius, 0, -90)])
    return line[np.abs(line[:, 1]) <= 10]


def handball(rng: np.random.Generator) -> list[Line]:
    """Handball, often shared with futsal."""
    lines = [*_rectangle(40, 20), _line((0, -10), (0, 10))]
    left = [_goal_area(6), _line((-13, -0.5), (-13, 0.5)), _line((-16, -0.08), (-16, 0.08))]
    if rng.random() < 0.8:
        left += _dashed(_goal_area(9), 0.15, 0.15)
    if rng.random() < 0.6:
        lines.append(_curve((0, 0), 3, 0, 360))
        left += [_curve((-20, 10), 0.25, -90, 0), _curve((-20, -10), 0.25, 0, 90)]
    return lines + _both_ends(left)


def volleyball(rng: np.random.Generator) -> list[Line]:
    lines, left = [*_rectangle(18, 9), _line((0, -4.5), (0, 4.5))], [_line((-3, -4.5), (-3, 4.5))]
    if rng.random() < 0.5:
        left += [dash for s in (1, -1) for dash in _dashed(_line((-3, s * 4.5), (-3, s * 6.25)), 0.15, 0.2)]
    return lines + _both_ends(left)


def badminton(rng: np.random.Generator) -> list[Line]:
    left = [_line((-1.98, -3.05), (-1.98, 3.05)), _line((-5.94, -3.05), (-5.94, 3.05)), _line((-6.7, 0), (-1.98, 0))]
    return _rectangle(13.4, 6.1) + [_line((-6.7, y), (6.7, y)) for y in (-2.59, 2.59)] + _both_ends(left)


def tennis(rng: np.random.Generator) -> list[Line]:
    left = [_line((-6.4, -4.115), (-6.4, 4.115)), _line((-6.4, 0), (0, 0))]
    return _rectangle(23.77, 10.97) + [_line((-11.885, y), (11.885, y)) for y in (-4.115, 4.115)] + _both_ends(left)


def small_basketball(rng: np.random.Generator) -> list[Line]:
    """A practice court: today's drawing, smaller, with some line missing."""
    size = rng.uniform((16, 10), (27, 14.5)) / (COURT_LENGTH_M, COURT_WIDTH_M)
    return [(line - _CENTRE) * size for _, line in line_polylines(STEP_M) if rng.random() < 0.9]


def old_basketball(rng: np.random.Generator) -> list[Line]:
    """Of our own court before 2010, kept in many halls: three points at 6.25 m, a key that widens to the baseline."""
    left: list[Line] = []
    if rng.random() < 0.7:
        radius = float(rng.choice([6.25, 6.25, 4.0, 6.0]))  # also those of the little ones
        left.append(np.concatenate([_line((_END, radius), (_HOOP, radius)), _curve((_HOOP, 0), radius, 90, -90),
                                    _line((_HOOP, -radius), (_END, -radius))]))
    if rng.random() < 0.6:
        left += [_line((_END, 3 * s), (_OLD_FREE_THROW, 1.8 * s)) for s in (1, -1)]
        left.append(_line((_OLD_FREE_THROW, 1.8), (_OLD_FREE_THROW, -1.8)))
    if rng.random() < 0.5:
        left += _dashed(_curve((_OLD_FREE_THROW, 0), 1.8, 90, 270), 0.35, 0.4)
    return _both_ends(left)


def small_marks(rng: np.random.Generator) -> list[Line]:
    """Of today's court, those that the template leaves out."""
    left: list[Line] = []
    if rng.random() < 0.7:  # no-charge semicircle
        left.append(np.concatenate([_line((_HOOP - 0.375, 1.25), (_HOOP, 1.25)), _curve((_HOOP, 0), 1.25, 90, -90),
                                    _line((_HOOP, -1.25), (_HOOP - 0.375, -1.25))]))
    if rng.random() < 0.6:  # places of the rebounders
        left += [_line((_END + x, s * 2.45), (_END + x, s * 2.55)) for x in (1.75, 2.6, 3.0, 3.85, 4.7) for s in (-1, 1)]
    if rng.random() < 0.5:  # throw-in and bench
        left += [_line((_END + 8.325, 7.5), (_END + 8.325, 7.65)), _line((_END + 5, 7.5), (_END + 5, 9.5))]
    return _both_ends(left)


def strays(rng: np.random.Generator) -> list[Line]:
    """Lines and arcs of nothing in particular, most of them square to the hall."""
    lines: list[Line] = []
    for _ in range(rng.integers(1, 6)):
        x, y = rng.uniform((-18, -10), (18, 10))
        if rng.random() < 0.6:
            slant = rng.normal(0, 3) if rng.random() < 0.7 else rng.uniform(0, 180)
            way, length = np.radians(rng.choice([0, 90]) + slant), rng.uniform(3, 25)
            lines.append(_line((x, y), (x + length * np.cos(way), y + length * np.sin(way))))
        else:
            start = rng.uniform(0, 360)
            lines.append(_curve((x, y), rng.uniform(0.8, 9), start, start + rng.uniform(60, 360)))
    return lines


def placed(lines: list[Line], shift: tuple[float, float], across: bool) -> list[Line]:
    """Lines drawn about their own centre taken to the hall: *shift* from the middle of our court, along it or across."""
    turned = [line[:, ::-1] * [1, -1] if across else line for line in lines]
    return [line + _CENTRE + shift for line in turned]


def _one(draw: Callable[[np.random.Generator], list[Line]], rng: np.random.Generator, spread: tuple[float, float]) -> list[Line]:
    return placed(draw(rng), tuple(rng.normal(0, spread)), across=False)


def _row(draw: Callable[[np.random.Generator], list[Line]], rng: np.random.Generator, apart: tuple[float, float],
         places: tuple[int, ...] = (-1, 0, 1)) -> list[Line]:
    """Courts across the hall, one next to the other, some of them missing."""
    gap = rng.uniform(*apart)
    return [line for k in places if rng.random() < 0.85
            for line in placed(draw(rng), (gap * k + rng.normal(0, 0.3), rng.normal(0, 0.5)), across=True)]


_LAYOUTS: tuple[tuple[float, Callable[[np.random.Generator], list[Line]]], ...] = (  # how often a hall has each
    (0.70, lambda rng: _one(handball, rng, (0.8, 0.5))),
    (0.30, lambda rng: _one(volleyball, rng, (0.5, 0.3))),
    (0.30, lambda rng: _row(volleyball, rng, (10, 14))),
    (0.35, lambda rng: _row(badminton, rng, (7, 10))),
    (0.12, lambda rng: _one(tennis, rng, (0.6, 0.6))),
    (0.45, lambda rng: _row(small_basketball, rng, (6.5, 11), places=(-1, 1))),
    (0.30, lambda rng: _one(strays, rng, (0.0, 0.0))),
)


def other_courts(rng: np.random.Generator) -> list[list[Line]]:
    """The courts of other sports in one hall, each of them to be painted in its own colour."""
    courts = [draw(rng) for often, draw in _LAYOUTS if rng.random() < often]
    return [lines for lines in courts if lines]
