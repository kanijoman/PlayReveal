"""What the court line model learns from (#188): pictures of courts (scripts/court_shots.py), seen from another place in
another hall (scripts/court_scene.py), as samples of a training (scripts/court_samples.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import court_floor  # noqa: E402
import court_samples  # noqa: E402
import court_scene  # noqa: E402
import court_shots  # noqa: E402

from playreveal.config import CameraConfig  # noqa: E402

_SIZE = (1280, 720)
_FLOOR, _LINES = (90, 140, 190), (250, 250, 250)


def _camera(target: tuple[float, float]) -> court_scene.Camera:
    """In the stands, looking at that point of the court."""
    return court_scene.aimed_camera(np.array([14.0, -8.0, 5.0]), np.array([*target, 0.0]), focal=900.0, size=_SIZE)


def _seen_from(camera: court_scene.Camera, colour: tuple[int, int, int] = _FLOOR) -> np.ndarray:
    """The picture of a court of one colour with a white square 1 m wide on each point (4k, 3k) of the floor."""
    canvas = np.full((_SIZE[1], _SIZE[0], 3), colour, np.uint8)
    for x in range(0, 29, 4):
        for y in range(0, 16, 3):
            corners = np.array([[x - 0.5, y - 0.5, 1], [x + 0.5, y - 0.5, 1], [x + 0.5, y + 0.5, 1], [x - 0.5, y + 0.5, 1]])
            ring = corners @ camera.floor().T
            if (ring[:, 2] > 0.5).all():
                cv2.fillPoly(canvas, [np.round(ring[:, :2] / ring[:, 2:]).astype(np.int32)], _LINES)
    return canvas


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    """An instant of one hall seen by two cameras, each looking at one half, and a picture of another hall."""
    nobody = np.zeros(_SIZE[::-1], np.uint8)
    for name, camera in (("left", _camera((8, 7))), ("right", _camera((20, 7)))):
        court_shots.save_picture(tmp_path, "hall-a", name, _seen_from(camera), nobody, camera.floor(), instant="1")
    somebody = nobody.copy()
    somebody[300:500, 600:660] = 255
    court_shots.save_picture(tmp_path, "hall-b", "0001", _seen_from(_camera((14, 7))), somebody, _camera((14, 7)).floor())
    (tmp_path / court_shots.PEOPLE).mkdir()
    person = np.dstack([np.full((200, 80, 3), (20, 20, 200), np.uint8), np.full((200, 80), 255, np.uint8)])
    cv2.imwrite(str(tmp_path / court_shots.PEOPLE / "1.png"), person)
    return tmp_path


def _on_the_floor(camera: court_scene.Camera, x: float, y: float) -> tuple[int, int]:
    """Row and column where that point of the court is seen."""
    seen = camera.see((x, y, 0.0))
    assert seen is not None
    return round(seen[1]), round(seen[0])


class TestShots:
    def test_the_pictures_of_an_instant_go_together(self, folder: Path) -> None:
        shots = {shot.hall: shot for shot in court_shots.load_shots(folder)}
        assert {hall: len(shot.pictures) for hall, shot in shots.items()} == {"hall-a": 2, "hall-b": 1}
        picture = shots["hall-b"].pictures[0]
        assert picture.read().shape == (*_SIZE[::-1], 3) and np.count_nonzero(picture.read_hidden()) == 200 * 60
        assert picture.to_image == pytest.approx(_camera((14, 7)).floor())
        assert len(court_shots.load_people(folder)) == 1

    def test_a_folder_with_nothing_to_learn_from(self, tmp_path: Path) -> None:
        assert court_shots.load_shots(tmp_path) == [] and court_shots.load_people(tmp_path) == []


class TestCamera:
    def test_a_random_one_stands_where_those_of_the_product_may_and_looks_at_the_court(self) -> None:
        for seed in range(50):
            camera = court_scene.random_camera(np.random.default_rng(seed), _SIZE)
            low, high = np.array(CameraConfig().camera_ranges_m).T
            assert (camera.position >= low).all() and (camera.position <= high).all()
            down = (camera.position[2] - np.linspace(0, 1.5, 31)) / -camera.rotation[2, 2]  # to heights the ball goes through
            aim = camera.position[:2] + down[:, None] * camera.rotation[2, :2]
            assert ((aim > (0.5, 1.5)) & (aim < (27.5, 13.5))).all(axis=1).any()

    def test_what_stands_on_the_floor_is_upright_in_the_picture(self) -> None:
        camera = _camera((10, 6))
        feet, head = camera.see((10, 6, 0)), camera.see((10, 6, 1.9))
        assert feet is not None and head is not None
        assert feet == pytest.approx([_SIZE[0] / 2 - 0.5, _SIZE[1] / 2 - 0.5]) and head[1] < feet[1] - 50
        assert camera.see((14, -30, 0)) is None  # behind it


class TestJoinViews:
    def test_two_halves_make_the_whole_floor(self, folder: Path) -> None:
        """The court seen from a third place: every square is where it should, whichever camera saw it."""
        shot = next(s for s in court_shots.load_shots(folder) if s.hall == "hall-a")
        camera = court_scene.aimed_camera(np.array([14.0, -12.0, 6.0]), np.array([14.0, 7.0, 0.0]), 620.0, _SIZE)
        joined = court_scene.join_views(shot, camera.floor(), _SIZE[::-1])
        for x in (4, 8, 12, 16, 20, 24):
            for y in (3, 6, 9, 12):
                assert joined.floor[_on_the_floor(camera, x, y)].min() > 200
                assert joined.floor[_on_the_floor(camera, x + 2, y + 1.5)] == pytest.approx(np.array(_FLOOR), abs=12)
        assert not joined.unknown[_on_the_floor(camera, 14, 7)] and not joined.people.any()

    def test_it_knows_what_nobody_saw_and_where_somebody_was(self, folder: Path) -> None:
        shot = next(s for s in court_shots.load_shots(folder) if s.hall == "hall-b")
        camera = court_scene.aimed_camera(np.array([14.0, -25.0, 12.0]), np.array([14.0, 7.0, 0.0]), 500.0, _SIZE)
        joined = court_scene.join_views(shot, camera.floor(), _SIZE[::-1])
        assert joined.unknown[_on_the_floor(camera, 0, 0)] and not joined.unknown[_on_the_floor(camera, 14, 8)]
        back = np.linalg.inv(_camera((14, 7)).floor()) @ [630, 400, 1]  # what that person hid of the floor
        assert joined.people[_on_the_floor(camera, *(back[:2] / back[2]))]


class TestSurroundings:
    def test_walls_rise_beyond_the_court_never_on_it(self, folder: Path) -> None:
        shots, camera = court_shots.load_shots(folder), _camera((14, 9))
        for seed in range(6):
            picture = np.full((*_SIZE[::-1], 3), 7, np.uint8)
            wall = court_scene.raise_walls(picture, camera.floor(), np.random.default_rng(seed), shots)
            assert wall[0].all() and not wall[_on_the_floor(camera, 14, 15)] and not wall[-1].any()
            assert (picture[~wall] == 7).all() and (picture[wall] != 7).mean() > 0.9

    def test_people_stand_on_the_floor_and_hide_it(self, folder: Path) -> None:
        camera, people = _camera((14, 7)), court_shots.load_people(folder)
        picture = np.full((*_SIZE[::-1], 3), 7, np.uint8)
        hidden = court_scene.stand_people(picture, camera, np.eye(3), people, np.random.default_rng(0))
        assert 0.005 < (hidden > 0).mean() < 0.5
        assert (picture[hidden > 0] == (20, 20, 200)).all() and (picture[hidden == 0] == 7).all()

    def test_a_broadcast_spoils_the_picture_but_moves_nothing(self) -> None:
        picture = np.full((200, 300, 3), 60, np.uint8)
        picture[80:120, 100:200] = 200
        spoilt = [court_scene.degrade(picture, np.random.default_rng(seed)) for seed in range(12)]
        assert all(s.shape == picture.shape and s.dtype == np.uint8 for s in spoilt)
        assert all(s[90:110, 110:190].mean() > s[10:60, 10:90].mean() + 30 for s in spoilt)
        assert len({s.tobytes() for s in spoilt}) == 12


def _with_lines(folder: Path, contrast: int) -> list[court_shots.Shot]:
    """The cameras of a folder in front of a floor with just the lines of our court, that much brighter than it."""
    for shot in court_shots.load_shots(folder):
        for picture in shot.pictures:
            image = np.full((*_SIZE[::-1], 3), _FLOOR, np.uint8)
            image[court_floor.line_labels(picture.to_image, _SIZE[::-1]) > 0] += np.uint8(contrast)
            hidden, name = picture.read_hidden(), picture.image.stem
            court_shots.save_picture(folder, shot.hall, name, image, hidden, picture.to_image, instant=shot.hall)
    court_shots._read.cache_clear()  # they have changed
    return court_shots.load_shots(folder)


class TestMaker:
    @pytest.mark.parametrize("share_real", [0.0, 1.0])
    def test_a_sample_shows_the_court_with_its_lines_labelled(self, folder: Path, share_real: float) -> None:
        maker = court_samples.Maker(tuple(_with_lines(folder, 60)), tuple(court_shots.load_people(folder)), share_real=share_real)
        for seed in range(8):
            rng = np.random.default_rng(seed)
            image, labels = maker.make(maker.shots[seed % 2], rng)
            assert image.shape == (*court_samples.CROP, 3) and labels.shape == court_samples.CROP
            assert set(np.unique(labels)) <= {*range(8), court_samples.IGNORE}
            assert ((labels > 0) & (labels < court_samples.IGNORE)).sum() > 300

    def test_nothing_is_asked_about_what_a_person_hides(self, folder: Path) -> None:
        maker = court_samples.Maker(tuple(s for s in court_shots.load_shots(folder) if s.hall == "hall-b"), (), share_real=1.0, share_painted=0.0)
        shares = [(maker.make(maker.shots[0], np.random.default_rng(seed))[1] == court_samples.IGNORE).mean() for seed in range(12)]
        assert max(shares) > 0.01

    @pytest.mark.parametrize(("contrast", "asked"), [(0, False), (15, True)])
    def test_a_line_that_nobody_can_see_is_not_asked_for(self, folder: Path, contrast: int, asked: bool) -> None:
        """One that wore off is not there for who watches a broadcast: to ask for it teaches to make lines up."""
        maker = court_samples.Maker(tuple(_with_lines(folder, contrast)), (), share_real=1.0, share_painted=0.0)
        for seed in range(6):
            labels = maker.make(maker.shots[seed % 2], np.random.default_rng(seed))[1]
            assert (((labels > 0) & (labels < court_samples.IGNORE)).sum() > 1500) == asked

    def test_a_sample_is_the_same_again(self, folder: Path) -> None:
        maker = court_samples.Maker(tuple(court_shots.load_shots(folder)), tuple(court_shots.load_people(folder)))
        (first, labels), (again, same) = (maker.make(maker.shots[0], np.random.default_rng(4)) for _ in range(2))
        assert np.array_equal(first, again) and np.array_equal(labels, same)

    def test_a_picture_without_court_is_an_error_not_an_endless_search(self, folder: Path) -> None:
        far = court_scene.aimed_camera(np.array([14.0, -8.0, 5.0]), np.array([90.0, -30.0, 0.0]), 900.0, _SIZE)
        court_shots.save_picture(folder, "hall-c", "0001", _seen_from(far), np.zeros(_SIZE[::-1], np.uint8), far.floor())
        shot = next(s for s in court_shots.load_shots(folder) if s.hall == "hall-c")
        with pytest.raises(ValueError, match="hall-c"):
            court_samples.Maker((shot,), (), share_real=1.0).make(shot, np.random.default_rng(0))
