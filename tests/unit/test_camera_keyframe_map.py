"""The keyframes of a match on one map (#187): how the camera turned and zoomed in each, from their links."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from playreveal.camera.keyframe_map import KeyframeMap, map_keyframes, put_back
from playreveal.camera.links import link_errors, pack_links
from playreveal.camera.model import CameraViews
from playreveal.config import CameraConfig, CourtTrackingConfig
from playreveal.court.matching import FrameMotion, match_frames
from tests.unit.camera_scene import SIZE, features_of, panning_camera, scenery

_CFG = CameraConfig()


def _motions(views: CameraViews, *, seed: int = 1, first: int = 0) -> dict[tuple[int, int], FrameMotion]:
    """Links between the views, numbered from *first*."""
    found = features_of(views, scenery(seed))
    pairs = [(i, j) for i in range(len(views)) for j in range(i + 1, len(views))]
    motions = {p: match_frames(found[p[0]], found[p[1]], CourtTrackingConfig()) for p in pairs}
    return {(i + first, j + first): m for (i, j), m in motions.items() if m is not None}


def _worst_px(found: KeyframeMap, motions: dict[tuple[int, int], FrameMotion]) -> float:
    """Worst of the (right) links between members: how far the map puts the points of one frame in the other.

    Pixels and not angles: without the court, a slightly longer focal with smaller turns fits a lens as well.
    """
    row = {keyframe: i for i, keyframe in enumerate(found.members)}
    links = pack_links({(row[a], row[b]): m for (a, b), m in motions.items() if a in row and b in row}, SIZE, _CFG)
    return float(link_errors(links, found.views).max())


class TestMapKeyframes:
    @pytest.mark.parametrize("lens", [0.0, 0.05])
    def test_every_keyframe_is_placed_from_one_basket_to_the_other(self, lens: float) -> None:
        motions = _motions(panning_camera(24, lens=lens))
        found = map_keyframes(motions, 24, SIZE, _CFG)
        assert sorted(found.members) == list(range(24)) and _worst_px(found, motions) < 1.5
        assert found.views.rotations[0] == pytest.approx(np.eye(3))  # seen from its first member

    def test_wrong_links_between_opposite_ends_do_not_fold_the_map_regression(self) -> None:
        """limahorta-domusa-1 (#187): a frame of each end taken for the same view folded the court in two."""
        motions = _motions(panning_camera(24))
        far = [(i, j) for i in range(24) for j in range(i + 6, 24) if (i, j) not in motions][:12]
        points = next(iter(motions.values())).first
        wrong = {pair: FrameMotion(np.eye(3), points, points, 1.0) for pair in far}
        found = map_keyframes(motions | wrong, 24, SIZE, _CFG)
        assert len(far) == 12 and sorted(found.members) == list(range(24)) and _worst_px(found, motions) < 1.5

    def test_the_frames_of_another_camera_are_left_out(self) -> None:
        """They link to each other, not to those of the main one: another position is never adjusted with it."""
        other = panning_camera(5, position=(4.0, -3.0, 2.0))
        motions = _motions(panning_camera(16)) | _motions(other, seed=2, first=16)
        found = map_keyframes(motions, 21, SIZE, _CFG)
        assert sorted(found.members) == list(range(16))

    def test_a_frame_whose_only_link_is_wrong_is_left_out(self) -> None:
        """A wipe or a crowd shot that happens to match: nothing says that the camera ever looked there."""
        motions = _motions(panning_camera(16))
        some = next(iter(motions.values()))
        skewed = np.array([[1.0, 0.45, -60.0], [0.0, 0.55, 40.0], [0.0, 0.0, 1.0]])  # no turn or zoom does this
        ends = np.column_stack([some.first, np.ones(some.inliers)]) @ skewed.T
        motions[(3, 16)] = FrameMotion(skewed, some.first, ends[:, :2].astype(np.float32), 1.0)
        assert sorted(map_keyframes(motions, 17, SIZE, _CFG).members) == list(range(16))

    def test_it_is_deterministic(self) -> None:
        motions = _motions(panning_camera(12))
        first, second = map_keyframes(motions, 12, SIZE, _CFG), map_keyframes(motions, 12, SIZE, _CFG)
        assert first.members == second.members and np.array_equal(first.views.rotations, second.views.rotations)

    @pytest.mark.parametrize("count", [0, 1, 5])
    def test_frames_with_nothing_in_common_are_no_map(self, count: int) -> None:
        assert len(map_keyframes({}, count, SIZE, _CFG).members) == min(count, 1)


class TestPutBack:
    def test_what_came_loose_returns_and_the_rest_does_not_move(self) -> None:
        truth, loose = panning_camera(16, lens=0.1), [4, 5, 6]
        motions, rotations = _motions(truth), truth.rotations.copy()
        rotations[loose] = Rotation.from_euler("y", 12, degrees=True).as_matrix() @ rotations[loose]
        back = put_back(replace(truth, rotations=rotations), motions, _CFG)
        rest = [i for i in range(16) if i not in loose]
        assert back is not None and np.array_equal(back.rotations[rest], truth.rotations[rest])
        assert np.abs(back.rotations - truth.rotations).max() < 0.005
        assert back.focals == pytest.approx(truth.focals, rel=0.01)

    def test_nothing_to_put_back(self) -> None:
        truth = panning_camera(16)
        assert put_back(truth, _motions(truth), _CFG) is None


def test_the_links_that_contradict_the_map_are_not_among_the_agreeing_ones() -> None:
    motions = _motions(panning_camera(16))
    pair, wrong = next((p, m) for p, m in motions.items() if p[0] > 0)
    found = map_keyframes(motions | {pair: replace(wrong, second=wrong.second + 80)}, 16, SIZE, _CFG)
    row = found.rows()
    agreeing = found.agreeing(motions | {pair: replace(wrong, second=wrong.second + 80)}, _CFG)
    assert (row[pair[0]], row[pair[1]]) not in agreeing and len(agreeing) == len(motions) - 1
