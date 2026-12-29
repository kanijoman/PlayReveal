"""How each person looks, in numbers (#22): those who dress alike are close, whoever is behind another says less, and a network
that is not on disk is said before going through the video."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from playreveal.config import LooksConfig
from playreveal.identification.looks import (
    Learnt,
    LookModel,
    colour_counts,
    garments,
    hidden_share,
    learnt_from_file,
    usual_colours,
)
from playreveal.identification.models import Looks

pytestmark = pytest.mark.unit

_RED, _BLUE, _WHITE, _BLACK = (30, 30, 200), (200, 60, 20), (235, 235, 235), (20, 20, 20)  # BGR


def person(shirt: tuple[int, int, int], shorts: tuple[int, int, int], height: int = 200, seed: int = 0) -> np.ndarray:
    """Someone standing on a wooden floor: the head, a shirt, the shorts and the legs, with the grain of a camera."""
    width = height // 2
    picture = np.full((height, width, 3), (120, 170, 210), np.uint8)
    left, right = round(0.25 * width), round(0.75 * width)
    for top, bottom, colour in ((0.02, 0.15, (90, 120, 180)), (0.15, 0.5, shirt), (0.5, 0.7, shorts), (0.7, 1.0, (90, 120, 180))):
        picture[round(top * height):round(bottom * height), left:right] = colour
    grain = np.random.default_rng(seed).normal(0, 6, picture.shape)
    return np.clip(picture + grain, 0, 255).astype(np.uint8)


class TestColours:
    def test_two_who_dress_alike_are_closer_than_two_who_do_not(self) -> None:
        seen = [person(_RED, _WHITE, seed=1), person(_RED, _WHITE, 90, seed=2), person(_BLUE, _WHITE, seed=3), person(_RED, _BLACK, seed=4)]
        counts = colour_counts(garments(seen))
        apart = np.linalg.norm(counts[0] - counts, axis=1)
        assert apart[1] < 0.3 * min(apart[2], apart[3])

    def test_the_two_garments_have_their_colours(self) -> None:
        shirt, shorts = np.median(garments([person(_RED, _WHITE)]), axis=2)[0]
        assert shirt[1] > 40 and shorts[0] > 85 and abs(shorts[1]) < 5  # CIE Lab: a is how red, L how light

    def test_the_floor_at_the_sides_does_not_change_their_colour(self) -> None:
        picture = person(_RED, _RED)
        picture[:, :41] = picture[:, 59:] = (120, 170, 210)  # someone seen from the side, narrower than their box
        assert usual_colours(garments([picture]))[0] == pytest.approx(usual_colours(garments([person(_RED, _RED)]))[0], abs=3)

    @pytest.mark.parametrize("size", [(9, 4), (3, 40), (900, 300)])
    def test_a_picture_of_any_size_has_them(self, size: tuple[int, int]) -> None:
        counts = colour_counts(garments([np.full((*size, 3), 128, np.uint8)]))
        assert np.isfinite(counts).all() and counts.shape == (1, 360)


class TestWhoIsBehindWhom:
    def test_the_one_whose_feet_are_nearer_covers_the_other(self) -> None:
        behind, before, apart = (100, 100, 200, 300), (150, 120, 250, 340), (600, 100, 700, 300)
        assert hidden_share(np.array([behind, before, apart], float)).tolist() == pytest.approx([50 * 180 / (100 * 200), 0.0, 0.0])

    def test_no_more_than_all_of_someone_can_be_hidden(self) -> None:
        crowd = np.array([(100, 100, 200, 300), (90, 90, 210, 310), (95, 95, 205, 320)], float)
        assert hidden_share(crowd)[0] == 1.0

    def test_nobody(self) -> None:
        assert hidden_share(np.empty((0, 4))).shape == (0,)


def _learnt(picture: int = 5) -> Learnt:
    """What tells from the first number of the network that someone is a player, and from the second a referee."""
    roles = np.zeros((picture, 3))
    roles[0, 0] = roles[1, 1] = 4.0
    axes = np.eye(picture)[:, :2]
    return Learnt(roles, np.zeros(3), np.zeros(picture), axes, np.zeros(360), np.eye(360)[:, :3])


class TestLookModel:
    @staticmethod
    def _model(network: object) -> LookModel:
        model = LookModel(LooksConfig(), "cpu", loader=lambda: network, learnt=_learnt())  # type: ignore[arg-type,return-value]
        model.load()
        return model

    def test_what_is_kept_of_each_person(self) -> None:
        seen = []

        def network(pictures: np.ndarray) -> np.ndarray:
            seen.append(pictures.shape)
            return np.eye(5)[: len(pictures)]  # the first one looks like a player and the second like a referee

        looks = self._model(network).look([person(_RED, _WHITE), person(_BLACK, _BLACK, 60)], np.array([0.0, 0.25]))
        assert seen == [(2, 256, 256, 3)]
        assert looks.roles.argmax(1).tolist() == [0, 1] and np.exp(looks.roles).sum(1) == pytest.approx([1.0, 1.0], abs=1e-3)
        assert looks.style.shape == (2, 5) and looks.colours.shape == (2, 6) and looks.hidden.tolist() == [0.0, 0.25]
        assert {array.dtype for array in looks} == {np.dtype(np.float16)}  # a match has a quarter of a million of them

    def test_the_picture_goes_in_as_the_network_learnt_red_first(self) -> None:
        got = []
        self._model(lambda pictures: got.append(pictures.copy()) or np.zeros((1, 5))).look(
            [np.full((50, 20, 3), (0, 0, 255), np.uint8)], np.zeros(1))
        assert got[0][0, 0, 0].tolist() == [255, 0, 0]

    def test_nobody_to_look_at(self) -> None:
        looks = self._model(lambda _: pytest.fail("there is nothing to see")).look([], np.empty(0))
        assert [len(array) for array in looks] == [0, 0, 0, 0] and looks.style.shape[1] == 5 and looks.roles.shape[1] == 3

    def test_without_its_weights_it_says_how_to_get_them(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="fetch_looks_weights"):
            LookModel(LooksConfig(weights=tmp_path / "none"), "cpu").load()


def test_what_was_learnt_from_the_bench_fits_the_network() -> None:
    learnt = learnt_from_file(LooksConfig().learnt)
    assert learnt.role_weights.shape == (768, 3) and learnt.colour_axes.shape[0] == 360
    assert learnt.picture_axes.shape[0] == 768 and all(np.isfinite(array).all() for array in learnt)


def test_looks_are_taken_and_joined_as_rows() -> None:
    one = Looks(*(np.arange(6.0).reshape(3, 2) for _ in range(3)), np.arange(3.0))
    assert one.take(np.array([2, 0])).hidden.tolist() == [2.0, 0.0]
    assert Looks.joined([one, one.take(np.array([1]))]).hidden.tolist() == [0.0, 1.0, 2.0, 1.0]
