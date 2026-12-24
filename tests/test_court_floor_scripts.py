"""Halls that do not exist, to train the court line model (#188): the lines of other sports (scripts/court_markings.py)
and their floor painted in a picture (scripts/court_floor.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import court_floor  # noqa: E402
import court_markings  # noqa: E402

from playreveal.court.court_lines import LINE_CLASSES, homography_projector, line_polylines  # noqa: E402

_MIDDLE = np.array([14.0, 7.5])
_FROM_ABOVE = np.array([[30.0, 0, 60], [0, 30.0, 60], [0, 0, 1]])  # 30 px a metre, 2 m around the court
_SHAPE = (570, 960)


def _extent(lines: list[np.ndarray]) -> np.ndarray:
    points = np.concatenate(lines)
    return points.max(axis=0) - points.min(axis=0)


class TestMarkings:
    @pytest.mark.parametrize(("sport", "size"), [
        ("handball", (40, 20)), ("volleyball", (18, 9)), ("badminton", (13.4, 6.1)), ("tennis", (23.77, 10.97))])
    def test_a_court_has_the_size_of_its_rules_about_its_centre(self, sport: str, size: tuple[float, float]) -> None:
        for seed in range(8):
            lines = getattr(court_markings, sport)(np.random.default_rng(seed))
            assert _extent(lines[:4]) == pytest.approx(size)  # its boundary, the first thing drawn
            points = np.concatenate(lines)
            assert points.max(axis=0) == pytest.approx(-points.min(axis=0), abs=1e-9)  # and nothing sticks out on one side

    def test_across_the_hall_its_long_side_goes_along_ours_short_one(self) -> None:
        drawn = court_markings.volleyball(np.random.default_rng(0))[:4]
        assert _extent(court_markings.placed(drawn, (0, 0), across=False)) == pytest.approx([18, 9])
        turned = court_markings.placed(drawn, (3, -1), across=True)
        assert _extent(turned) == pytest.approx([9, 18])
        assert np.concatenate(turned).mean(axis=0) == pytest.approx(_MIDDLE + [3, -1], abs=0.05)

    def test_the_old_three_point_line_is_half_a_metre_inside_todays(self) -> None:
        """The trap of claret-tgn-1: both are there, in the same colour."""
        drawn = [line for seed in range(40) for line in court_markings.old_basketball(np.random.default_rng(seed))]
        reach = {round(float(np.hypot(*(line - [-14 + 1.575, 0]).T).min()), 2) for line in drawn if len(line) > 150 and line[:, 0].max() < 0}
        assert 6.25 in reach and max(reach) < 6.7

    def test_a_hall_is_drawn_the_same_again_and_no_two_are_alike(self) -> None:
        halls = [court_markings.other_courts(np.random.default_rng(seed)) for seed in (5, 5, 6)]
        first, again, other = (np.concatenate([line for court in hall for line in court]) for hall in halls)
        assert np.array_equal(first, again) and not np.array_equal(first[:50], other[:50])

    def test_everything_drawn_is_in_the_hall(self) -> None:
        """Whatever the draw: no empty court, no line that is a single point, nothing in the next street."""
        for seed in range(150):
            for court in court_markings.other_courts(np.random.default_rng(seed)):
                assert court and all(len(line) > 1 for line in court)
                assert np.abs(np.concatenate(court) - _MIDDLE).max() < 45


def _from_the_stands(position: tuple[float, float, float], target: tuple[float, float, float], focal: float) -> np.ndarray:
    """The homography of a camera there that looks at a point of the hall."""
    ahead = np.subtract(target, position) / np.linalg.norm(np.subtract(target, position))
    right = np.cross(ahead, (0, 0, 1.0)) / np.linalg.norm(np.cross(ahead, (0, 0, 1.0)))
    rotation = np.stack([right, np.cross(ahead, right), ahead])
    inside = np.array([[focal, 0, _SHAPE[1] / 2], [0, focal, _SHAPE[0] / 2], [0, 0, 1.0]])
    return inside @ np.column_stack([rotation[:, 0], rotation[:, 1], -rotation @ np.array(position)])


_FROM_THE_SIDE = _from_the_stands((14, -9, 5), (24, 7, 0), 900)  # the left end of the court is behind it


class TestLabels:
    @pytest.mark.parametrize("to_image", [_FROM_ABOVE, _FROM_THE_SIDE])
    def test_each_line_is_where_the_camera_sees_it(self, to_image: np.ndarray) -> None:
        labels = court_floor.line_labels(to_image, _SHAPE)
        seen = 0
        for cls, line in line_polylines(0.25):
            pixels, front = homography_projector(to_image)(line)
            inside = front & (pixels > 2).all(axis=1) & (pixels < np.array(_SHAPE[::-1]) - 3).all(axis=1)
            column, row = pixels[inside].round().astype(int).T
            if len(row) > 20:
                assert (labels[row, column] != cls).mean() < 0.15  # only where another line goes over it
            seen += len(row)
        assert seen > 300

    def test_what_is_behind_the_camera_is_not_drawn_in_front(self) -> None:
        """A homography also gives a pixel to what is behind, upside down and across the picture."""
        labels = court_floor.line_labels(_FROM_THE_SIDE, _SHAPE)
        row, column = np.nonzero(labels)
        floor = np.column_stack([column, row, np.ones(len(row))]) @ np.linalg.inv(_FROM_THE_SIDE).T
        x, y = (floor[:, :2] / floor[:, 2:]).T
        assert x.min() > -0.5 and x.max() < 28.5 and y.min() > -0.5 and y.max() < 15.5

    @pytest.mark.parametrize(("scale", "rows"), [(200, 10), (20, 5)])
    def test_a_line_is_as_wide_as_it_is_painted_but_never_too_thin_to_learn(self, scale: float, rows: int) -> None:
        to_image = np.array([[scale, 0, 50.0], [0, scale, 50.0 + 0.025 * scale], [0, 0, 1]])  # the near sideline, on row 50
        labels = court_floor.line_labels(to_image, (300, 960))
        painted = np.flatnonzero(labels[:, round(50 + 3 * scale)] == LINE_CLASSES.index("sideline"))
        assert painted.mean() == pytest.approx(50, abs=0.5) and len(painted) == pytest.approx(rows, abs=1)


    def test_what_is_labelled_is_the_paint(self) -> None:
        """At 100 px a metre, 5 px of line: the sideline up to the court and the side of the key inside of it."""
        labels = court_floor.line_labels(np.array([[100.0, 0, 50.0], [0, 100.0, 50.0], [0, 0, 1]]), (1600, 2900))
        down = labels[:, 350]  # x = 3 m: through both sidelines, corners of three and sides of the key
        for name, first, last in (("sideline", -0.05, 15.05), ("key", 5.05, 9.95), ("three_point", 0.90, 14.10)):
            painted = (np.flatnonzero(down == LINE_CLASSES.index(name)) - 50) / 100
            assert (painted.min(), painted.max()) == pytest.approx((first, last), abs=0.011)


class TestPaint:
    def _picture(self) -> np.ndarray:
        picture = np.full((*_SHAPE, 3), 150, np.uint8)
        picture[:, _SHAPE[1] // 2 :] = 75  # half of the hall in the shade
        return picture

    def test_the_people_are_in_front_of_the_paint(self) -> None:
        picture, people = self._picture(), np.zeros(_SHAPE, np.uint8)
        people[200:400, 300:380] = 255
        halls = [court_floor.paint_hall(picture, _FROM_ABOVE, people, np.random.default_rng(seed))[0] for seed in range(8)]
        assert all(np.array_equal(hall[people > 0], picture[people > 0]) for hall in halls)
        assert np.mean([(hall != picture).any() for hall in halls]) > 0.7  # now and then a hall stays as it was
        assert np.array_equal(picture, self._picture())  # and the original always does

    def test_a_new_floor_is_lit_like_the_one_it_covers(self) -> None:
        floor = court_floor.Floor(self._picture().astype(np.float32), _FROM_ABOVE, np.zeros(_SHAPE, np.uint8))
        court_floor.lay_floor(floor, np.random.default_rng(1))
        light, shade = floor.image[100:480, 150:350].mean(), floor.image[100:480, 610:810].mean()
        assert shade / light == pytest.approx(0.5, abs=0.08)

    def test_our_lines_are_painted_where_they_are_labelled(self) -> None:
        for to_image in (_FROM_ABOVE, _FROM_THE_SIDE):
            floor = court_floor.Floor(np.full((*_SHAPE, 3), 60, np.float32), to_image, np.zeros(_SHAPE, np.uint8))
            white = [court_floor.Paint(np.full(3, 240, np.float32), 1.0)] * len(LINE_CLASSES)
            court_floor.paint_our_court(floor, np.random.default_rng(0), white, plain=True)
            painted, labelled = floor.image.max(axis=2) > 80, court_floor.line_labels(to_image, _SHAPE) > 0
            around = cv2.dilate(labelled.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            assert not (painted & ~around).any()
            assert (cv2.dilate(painted.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)[labelled].mean() > 0.99

    def test_some_halls_paint_parts_of_our_court_in_another_colour(self) -> None:
        """As limahorta-domusa-1 (white keys, yellow three points) and adareva-sevilla-1 (purple boundary)."""
        halls = [np.stack([paint.colour for paint in court_floor.our_paints(np.random.default_rng(seed))]) for seed in range(200)]
        parts = [("sideline", "baseline"), ("halfway", "centre_circle"), ("key", "free_throw_circle")]
        for first, second in parts:  # what is painted together looks the same
            assert all(np.array_equal(hall[LINE_CLASSES.index(first)], hall[LINE_CLASSES.index(second)]) for hall in halls)
        colours = [len(np.unique(hall[1:], axis=0)) for hall in halls]
        assert 0.3 < np.mean(np.array(colours) > 1) < 0.8 and max(colours) > 2

    @pytest.mark.parametrize("floor", [(170, 215, 235), (30, 60, 110)])  # pale wood and dark
    def test_our_lines_on_a_new_floor_are_as_faint_as_in_real_halls(self, floor: tuple[int, int, int]) -> None:
        """In claret-tgn-1 most lines are fewer than 10 levels of 255 from the floor, and who has never been shown such
        lines does not see them. But those that nobody could see, white on pale wood, are not asked for."""
        colour = np.array(floor, np.float32)
        halls = [court_floor.our_paints(np.random.default_rng(seed), over=colour)[1:] for seed in range(200)]
        contrast = np.array([[np.abs(paint.colour - colour).max() * paint.strength for paint in hall] for hall in halls])
        assert contrast.min() >= 10
        assert 0.15 < (contrast < 20).mean() < 0.4 and (contrast > 60).mean() > 0.2

    def test_worn_paint_lets_the_floor_be_seen(self) -> None:
        floor = court_floor.Floor(np.full((*_SHAPE, 3), 100, np.float32), _FROM_ABOVE, np.zeros(_SHAPE, np.uint8))
        floor.draw([np.array([[2.0, 5.0], [20.0, 5.0]])], court_floor.Paint(np.full(3, 200, np.float32), 0.2), width=0.3)
        assert floor.image[210, 300] == pytest.approx([120] * 3, abs=2) and floor.image[230, 300] == pytest.approx([100] * 3)

    def test_a_hall_is_painted_the_same_again(self) -> None:
        nobody = np.zeros(_SHAPE, np.uint8)
        first, again = (court_floor.paint_hall(self._picture(), _FROM_THE_SIDE, nobody, np.random.default_rng(3))[0] for _ in range(2))
        assert np.array_equal(first, again)
