"""Finding the court on the map of the keyframes with nothing but its lines (#187)."""

from __future__ import annotations

import numpy as np
import pytest

from playreveal.camera.court_search import find_court
from playreveal.camera.keyframe_map import KeyframeMap
from playreveal.camera.line_evidence import line_maps, line_share
from playreveal.camera.model import CameraViews
from playreveal.config import CameraConfig
from tests.unit.camera_scene import SIZE, line_labels, panning_camera

_QUICK = CameraConfig(search_cameras=20_000)  # the drawn lines are perfect: fewer guesses are enough


def _map_of(truth: CameraViews, *, focal: float = 1.0) -> KeyframeMap:
    """The map that the links would give: as seen from its root, with nothing about where the court is."""
    seen = truth.rotations @ truth.rotations[0].T
    return KeyframeMap(list(range(len(truth))), CameraViews(seen, truth.focals * focal, np.zeros(3), 0.0, truth.size))


def _look_error_deg(found: CameraViews, truth: CameraViews) -> float:
    cosines = np.einsum("nj,nj->n", found.rotations[:, 2], truth.rotations[:, 2])
    return float(np.degrees(np.arccos(cosines.clip(-1, 1))).max())


class TestFindCourt:
    @pytest.mark.parametrize("position", [(14.6, -9.0, 5.5), (12.0, -5.0, 4.0), (16.5, -14.0, 7.5)])
    def test_it_places_every_view_from_the_lines_alone(self, position: tuple[float, float, float]) -> None:
        """No point of the court is given, nor where the camera stands: every hall has its own."""
        truth = panning_camera(12, position=position)
        labels = line_labels(truth)
        maps = line_maps(labels, SIZE, None)
        found = find_court(_map_of(truth), maps, labels, _QUICK)
        assert found is not None and line_share(maps, found, _QUICK) > 0.9
        assert found.position == pytest.approx(position, abs=0.5) and _look_error_deg(found, truth) < 1.0

    def test_lines_of_another_sport_do_not_mislead_it(self) -> None:
        """Pieces of other markings labelled as court lines, as on a multi-sport floor."""
        truth = panning_camera(12)
        labels, rng = line_labels(truth), np.random.default_rng(0)
        for image in labels:
            for _ in range(3):
                row, column = rng.integers(200, 500), rng.integers(0, 700)
                image[row : row + 3, column : column + 200] = rng.integers(1, 8)
        found = find_court(_map_of(truth), line_maps(labels, SIZE, None), labels, _QUICK)
        assert found is not None and found.position == pytest.approx(truth.position, abs=0.5)

    def test_a_label_image_one_row_taller_than_the_picture_is_read_whole_regression(self) -> None:
        """casablanca-manresa-1: 1048 rows are 349 at the analysis width and 524 at that of the line model."""
        truth = panning_camera(6)
        labels = [np.vstack([image, np.full((1, 960), 1, np.uint8)]) for image in line_labels(truth)]
        cfg = CameraConfig(search_cameras=3000)
        assert find_court(_map_of(truth), line_maps(labels, SIZE, None), labels, cfg) is not None

    def test_without_lines_there_is_no_court(self) -> None:
        blank = [np.zeros((540, 960), np.uint8)] * 6
        assert find_court(_map_of(panning_camera(6)), line_maps(blank, SIZE, None), blank, _QUICK) is None

    def test_it_is_deterministic(self) -> None:
        truth = panning_camera(8)
        labels = line_labels(truth)
        maps, cfg = line_maps(labels, SIZE, None), CameraConfig(search_cameras=3000)
        first, second = (find_court(_map_of(truth), maps, labels, cfg) for _ in range(2))
        assert first is not None and second is not None and np.array_equal(first.position, second.position)
