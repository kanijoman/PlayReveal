"""The court lines that the model labels in each frame, as evidence for the camera (#187)."""

from __future__ import annotations

import numpy as np
import pytest

from playreveal.camera.adjust import adjust, free_unknowns
from playreveal.camera.line_evidence import LineEvidence, line_maps, line_share
from playreveal.camera.links import LinkEvidence, pack_links
from playreveal.camera.model import CameraViews
from playreveal.config import CameraConfig, CourtTrackingConfig
from playreveal.court.matching import match_frames
from tests.unit.camera_scene import SIZE, features_of, line_labels, panning_camera, scenery

_CFG = CameraConfig()
_W, _H = SIZE


def _one_line(cls: int, column: int, width: int = 960) -> np.ndarray:
    labels = np.zeros((width * _H // _W, width), np.uint8)
    labels[:, column] = cls
    return labels


def _all_links(views: CameraViews) -> LinkEvidence:
    found = features_of(views, scenery(1))
    pairs = [(i, j) for i in range(len(views)) for j in range(i + 1, len(views))]
    motions = {p: m for p in pairs if (m := match_frames(found[p[0]], found[p[1]], CourtTrackingConfig())) is not None}
    return LinkEvidence(pack_links(motions, SIZE, _CFG), 2.0)


class TestLineMaps:
    def test_they_measure_the_way_to_the_line_of_each_class_in_analysis_pixels(self) -> None:
        maps = line_maps([_one_line(3, 480)], SIZE, None)
        middle = 480.5 / 1.5  # of that column, one of 960, in a picture 640 wide
        pixels = np.array([[[middle, 100.0], [middle + 10, 100.0], [middle - 10, 100.0], [100.0, 100.0]]])
        distance, seen, _ = maps.read(np.array([0]), np.full(4, 3), pixels, cap=24.0)
        assert seen.all() and distance[0] == pytest.approx([0.0, 10.0, 10.0, 24.0], abs=0.35)
        assert distance[0, 1] == pytest.approx(distance[0, 2], abs=0.15)  # not shifted to either side

    def test_a_thick_line_is_measured_from_its_middle(self) -> None:
        """From its nearest edge, nothing would say where inside the band the line is: 0.16 m instead of 0.12."""
        labels = np.zeros((540, 960), np.uint8)
        labels[300:307] = 1  # seven rows, the middle one is 303
        middle = (303.5) / 1.5
        pixels = np.array([[[100.0, middle], [100.0, middle - 1.5], [100.0, middle + 1.5], [100.0, middle + 8]]])
        distance, _, _ = line_maps([labels], SIZE, None).read(np.array([0]), np.ones(4, int), pixels, cap=24.0)
        assert distance[0] == pytest.approx([0.0, 1.5, 1.5, 8.0], abs=0.35)

    def test_the_lines_of_other_classes_do_not_count(self) -> None:
        maps = line_maps([_one_line(3, 480)], SIZE, None)
        distance, _, _ = maps.read(np.array([0]), np.array([5]), np.array([[[320.0, 100.0]]]), cap=24.0)
        assert distance[0, 0] == 24.0

    def test_what_the_graphics_hide_or_the_picture_leaves_out_is_not_seen(self) -> None:
        hidden = np.zeros((_H, _W), bool)
        hidden[:50] = True
        maps = line_maps([_one_line(3, 480)], SIZE, hidden)
        pixels = np.array([[[320.0, 20.0], [320.0, 200.0], [-5.0, 200.0], [320.0, 900.0]]])
        assert maps.read(np.array([0]), np.full(4, 3), pixels, cap=24.0)[1][0].tolist() == [False, True, False, False]


class TestLineShare:
    def test_it_tells_the_right_camera_from_one_turned_a_little(self) -> None:
        truth = panning_camera(8)
        maps = line_maps(line_labels(truth), SIZE, None)
        step = np.zeros(4 * 8 + 4)
        step[1:-4:4] = np.radians(2.0)
        assert line_share(maps, truth, _CFG) > 0.97 and line_share(maps, truth.moved(step), _CFG) < 0.5

    def test_without_lines_nothing_is_explained(self) -> None:
        truth = panning_camera(3)
        assert line_share(line_maps([np.zeros((540, 960), np.uint8)] * 3, SIZE, None), truth, _CFG) == 0.0


class TestLineEvidence:
    @pytest.mark.parametrize("lens", [0.0, 0.1])
    def test_its_slope_is_the_measured_one(self, lens: float) -> None:
        truth = panning_camera(3, lens=lens)
        step = np.random.default_rng(0).normal(0, 0.004, 16)
        views, evidence = truth.moved(step), LineEvidence(line_maps(line_labels(truth), SIZE, None), 24.0, _CFG)
        equations, size = evidence.equations(views), 1e-4
        slope = np.bincount(equations.unknowns.ravel(), equations.slope.ravel(), 16)
        measured = np.array([(evidence.cost(views.moved(e)) - evidence.cost(views.moved(-e))) / (2 * size)
                             for e in np.eye(16) * size])
        assert np.corrcoef(2 * slope, measured)[0, 1] > 0.995  # the maps are pixels: not smooth to the last digit
        assert 2 * slope == pytest.approx(measured, abs=0.12 * np.abs(measured).max())

    @pytest.mark.parametrize("lens", [-0.05, 0.0, 0.12])
    def test_with_the_links_it_gives_back_the_whole_camera(self, lens: float) -> None:
        """Position, lens and focals: what the links alone leave open."""
        truth = panning_camera(16, lens=lens)
        maps, links = line_maps(line_labels(truth), SIZE, None), _all_links(truth)
        step = np.zeros(4 * 16 + 4)
        step[3:-4:4], step[-4:-1], step[-1] = 0.03, [0.3, -0.3, 0.2], -lens  # 3 % too long, 45 cm away, no lens
        views, free = truth.moved(step), free_unknowns(16, position=True, lens=True)
        for cap in (24.0, 6.0, 4.0):
            views = adjust(views, [links, LineEvidence(maps, cap, _CFG)], free, _CFG)
        assert views.position == pytest.approx(truth.position, abs=0.15) and views.lens == pytest.approx(lens, abs=0.01)
        assert views.focals == pytest.approx(truth.focals, rel=0.01) and line_share(maps, views, _CFG) > 0.95
