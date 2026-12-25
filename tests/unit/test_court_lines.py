"""Where the lines of the court are painted (playreveal/court/court_lines.py).

The rules measure to an edge of each line, 5 cm wide: those that limit the court are outside its 28 x 15 m and
every other one is inside what it limits. The template goes down the middle of the paint, which is what a
picture shows (measured on the 15 halls of DeepSportRadar, #188).
"""

from __future__ import annotations

import numpy as np
import pytest

from playreveal.court.court_lines import (
    LINE_CLASSES,
    homography_projector,
    line_polylines,
    line_template,
)

pytestmark = pytest.mark.unit

_HALF = 0.025


def _lines(name: str) -> list[np.ndarray]:
    return [points for cls, points in line_polylines(0.02) if LINE_CLASSES[cls] == name]


def _extent(points: np.ndarray) -> list[float]:
    return [float(v) for v in (*points.min(axis=0), *points.max(axis=0))]


class TestTheMiddleOfThePaint:
    def test_the_lines_that_limit_the_court_are_outside_of_it(self) -> None:
        low, high = -_HALF, 15 + _HALF
        assert sorted(_extent(p) for p in _lines("sideline")) == [
            pytest.approx([-_HALF, y, 28 + _HALF, y]) for y in (low, high)]
        assert sorted(_extent(p) for p in _lines("baseline")) == [
            pytest.approx([x, low, x, high]) for x in (-_HALF, 28 + _HALF)]

    def test_the_halfway_line_is_centred_and_reaches_both_sidelines(self) -> None:
        assert _extent(_lines("halfway")[0]) == pytest.approx([14, -_HALF, 14, 15 + _HALF])

    @pytest.mark.parametrize(("name", "centres", "radius"), [
        ("centre_circle", [(14, 7.5)], 1.8),
        ("free_throw_circle", [(5.8 - _HALF, 7.5), (22.2 + _HALF, 7.5)], 1.8),  # centred on the free-throw line
        ("three_point", [(1.575, 7.5), (26.425, 7.5)], 6.75),
    ])
    def test_the_curves_are_inside_their_radius(self, name: str, centres: list[tuple[float, float]], radius: float) -> None:
        curves = [p for p in _lines(name) if len(np.unique(p[:, 1].round(6))) > 2]
        assert len(curves) == len(centres)
        for points, centre in zip(sorted(curves, key=lambda p: p[:, 0].mean()), centres, strict=True):
            assert np.hypot(*(points - centre).T) == pytest.approx(radius - _HALF)

    def test_the_key_is_4_90_wide_and_ends_5_80_from_the_baseline_paint_included(self) -> None:
        x = {round(float(v), 6) for p in _lines("key") for v in _extent(p)[::2]}
        y = {round(float(v), 6) for p in _lines("key") for v in _extent(p)[1::2]}
        assert x == {-_HALF, 5.775, 22.225, 28.025} and y == {5.075, 9.925}

    def test_the_corner_of_the_three_point_line_meets_its_arc(self) -> None:
        arcs = [p for p in _lines("three_point") if len(np.unique(p[:, 1].round(6))) > 2]
        straight = [p for p in _lines("three_point") if len(np.unique(p[:, 1].round(6))) == 1]
        assert {round(float(p[0, 1]), 6) for p in straight} == {0.925, 14.075}
        ends = np.concatenate([p[[0, -1]] for p in arcs])
        assert all(np.hypot(*(ends - p[-1]).T).min() < 1e-6 for p in straight)


def test_the_template_says_which_way_each_line_goes() -> None:
    points, tangents, classes = line_template(0.1)
    assert len(points) == len(tangents) == len(classes) and np.hypot(*tangents.T) == pytest.approx(1.0)
    along = np.abs(tangents[classes == LINE_CLASSES.index("sideline")])
    assert along == pytest.approx(np.tile([1.0, 0.0], (len(along), 1)))


def test_a_homography_says_what_is_in_front_of_the_camera() -> None:
    project = homography_projector(np.array([[1.0, 0, 0], [0, 1.0, 0], [0, -0.1, 1.0]]))  # the horizon, at y = 10
    pixels, front = project(np.array([[2.0, 5.0], [2.0, 20.0]]))
    assert front.tolist() == [True, False] and pixels[0] == pytest.approx([4.0, 10.0])
