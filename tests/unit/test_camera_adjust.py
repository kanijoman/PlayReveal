"""Fitting the camera to what its frames have in common (#187): the links and the solver they share."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from playreveal.camera.adjust import UsualLens, adjust, free_unknowns
from playreveal.camera.line_evidence import LineEvidence, line_maps
from playreveal.camera.links import LinkEvidence, link_errors, pack_links
from playreveal.camera.model import CameraViews
from playreveal.config import CameraConfig, CourtTrackingConfig
from playreveal.court.matching import FrameMotion, match_frames
from tests.unit.camera_scene import (
    SIZE,
    court_error_m,
    features_of,
    line_labels,
    panning_camera,
    scenery,
)

_CFG = CameraConfig()
_TRACK = CourtTrackingConfig()


def _motions(views: CameraViews, seed: int = 1) -> dict[tuple[int, int], FrameMotion]:
    found = features_of(views, scenery(seed))
    pairs = [(i, j) for i in range(len(views)) for j in range(i + 1, len(views))]
    return {p: m for p in pairs if (m := match_frames(found[p[0]], found[p[1]], _TRACK)) is not None}


def _nudged(views: CameraViews, seed: int = 0) -> CameraViews:
    """Every view but the first turned about two degrees and zoomed a few per cent off its place."""
    step = np.random.default_rng(seed).normal(0, 0.03, 4 * len(views) + 4)
    step[:4], step[-4:] = 0.0, 0.0
    return views.moved(step)


def _bent(views: CameraViews, share: float) -> CameraViews:
    """As if the camera had turned that much less from end to end: the more a view looks aside, the farther off it is."""
    ahead = views.rotations[:, 2]
    aside = np.unwrap(np.arctan2(ahead[:, 0], ahead[:, 1]))
    turn = share * (aside - aside.mean())
    cos, sin, zero = np.cos(turn), np.sin(turn), np.zeros(len(views))
    about_vertical = np.stack([cos, -sin, zero, sin, cos, zero, zero, zero, zero + 1], axis=-1).reshape(-1, 3, 3)
    return replace(views, rotations=views.rotations @ about_vertical, lens=0.0)


def _turned_deg(views: CameraViews, truth: CameraViews) -> np.ndarray:
    """Angle between where each view looks and where it should."""
    cosines = np.einsum("nj,nj->n", views.rotations[:, 2], truth.rotations[:, 2])
    return np.degrees(np.arccos(cosines.clip(-1, 1)))


class TestPackLinks:
    def test_a_link_keeps_a_few_points_that_cover_what_both_frames_see(self) -> None:
        motions = _motions(panning_camera(6))
        links = pack_links(motions, SIZE, _CFG)
        assert links.start.shape == links.end.shape == (len(motions), _CFG.link_points, 2)
        for (motion, start, real) in zip(motions.values(), links.start, links.real, strict=True):
            assert np.ptp(start[real], axis=0) == pytest.approx(np.ptp(motion.first, axis=0), rel=0.25)

    def test_a_frame_with_many_links_does_not_weigh_more_than_one_with_a_single_one(self) -> None:
        """Crowded parts of the court would otherwise decide for the frames that few others see."""
        motion = next(iter(_motions(panning_camera(6)).values()))
        links = pack_links({(0, 1): motion, (0, 2): motion, (0, 3): motion, (4, 5): motion}, SIZE, _CFG)
        assert links.weight[3] == pytest.approx(links.weight[0] * np.sqrt(3))

    def test_no_links(self) -> None:
        assert len(pack_links({}, SIZE, _CFG).weight) == 0


class TestLinkEvidence:
    @pytest.mark.parametrize("lens", [0.0, 0.1])
    def test_its_slope_is_the_measured_one(self, lens: float) -> None:
        truth = panning_camera(5, lens=lens)
        evidence = LinkEvidence(pack_links(_motions(truth), SIZE, _CFG), 4.0)
        views, step = _nudged(truth), 1e-5
        equations = evidence.equations(views)
        slope = np.bincount(equations.unknowns.ravel(), equations.slope.ravel(), 4 * len(views) + 4)
        measured = [(evidence.cost(views.moved(e)) - evidence.cost(views.moved(-e))) / (2 * step)
                    for e in np.eye(4 * len(views) + 4) * step]
        assert 2 * slope == pytest.approx(np.array(measured), rel=1e-3, abs=1e-4)


class TestAdjust:
    @pytest.mark.parametrize("lens", [0.0, 0.1])
    def test_links_alone_give_back_how_the_camera_turned_and_zoomed(self, lens: float) -> None:
        truth = panning_camera(12, lens=lens)
        links = pack_links(_motions(truth), SIZE, _CFG)
        views = _nudged(truth)
        for scale in (15.0, 2.0):
            views = adjust(views, [LinkEvidence(links, scale)], free_unknowns(12, fixed_rotation=0), _CFG)
        assert _turned_deg(views, truth).max() < 0.1
        assert views.focals == pytest.approx(truth.focals, rel=0.01)
        assert np.median(link_errors(links, views)) < 1.0  # px: the noise of the features

    def test_wrong_links_do_not_drag_the_frames_they_join(self) -> None:
        truth = panning_camera(12)
        motions = _motions(truth)
        far = [(i, j) for i in range(12) for j in range(i + 1, 12) if (i, j) not in motions][:4]
        still = next(iter(motions.values()))  # «the camera did not move» between views with nothing in common
        motions |= {pair: FrameMotion(np.eye(3), still.first, still.first, 1.0) for pair in far}
        links = pack_links(motions, SIZE, _CFG)
        views = _nudged(truth)
        for scale in (15.0, 2.0):
            views = adjust(views, [LinkEvidence(links, scale)], free_unknowns(12, fixed_rotation=0), _CFG)
        assert len(far) == 4 and _turned_deg(views, truth).max() < 0.2

    def test_it_goes_on_while_it_gets_somewhere_regression(self) -> None:
        """A lens bends the map of the keyframes. Cut short after 20 steps, the adjustment left one end of a hall 0.7 m
        off, with half of the lines in their place: enough to be taken for good (#188)."""
        truth = panning_camera(13, position=(15.0, -6.0, 5.3), lens=0.14)
        links, maps = pack_links(_motions(truth), SIZE, _CFG), line_maps(line_labels(truth), SIZE, None)
        views = _bent(truth, 0.3)
        assert court_error_m(views, truth) > 1.5
        for scale, cap in _CFG.adjust_stages_px:
            evidence = [LinkEvidence(links, scale), LineEvidence(maps, cap, _CFG), UsualLens(_CFG.usual_lens)]
            views = adjust(views, evidence, free_unknowns(13, position=True, lens=True), _CFG)
        assert court_error_m(views, truth) < 0.1

    def test_what_is_not_free_stays(self) -> None:
        truth = panning_camera(8)
        views = _nudged(truth)
        moved = adjust(views, [LinkEvidence(pack_links(_motions(truth), SIZE, _CFG), 2.0)],
                       free_unknowns(8, fixed_rotation=0), _CFG)
        assert np.array_equal(moved.rotations[0], views.rotations[0])
        assert np.array_equal(moved.position, views.position) and moved.lens == views.lens
        assert not np.array_equal(moved.rotations[1], views.rotations[1])

    def test_it_never_ends_worse_than_it_began(self) -> None:
        truth = panning_camera(8)
        evidence = LinkEvidence(pack_links(_motions(truth), SIZE, _CFG), 2.0)
        assert evidence.cost(adjust(truth, [evidence], free_unknowns(8), _CFG)) <= evidence.cost(truth)
