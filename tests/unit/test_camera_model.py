"""The camera of a match (#187): where it sees a point, and which point of the court a pixel is."""

from __future__ import annotations

import numpy as np
import pytest

from playreveal.camera.model import (
    CameraViews,
    bend,
    bend_jacobian,
    closest_views,
    image_to_court,
    project,
    spread_views,
    to_floor,
    unbend,
)
from tests.unit.camera_scene import SIZE, panning_camera

_W, _H = SIZE
_LENSES = [-0.08, 0.0, 0.13]  # what the bench clips span


def _corners_and_edges() -> np.ndarray:
    """Pixels from the centre, up to the corners of the picture."""
    return np.stack(np.meshgrid(np.linspace(-_W / 2, _W / 2, 9), np.linspace(-_H / 2, _H / 2, 7)), -1).reshape(-1, 2)


class TestLens:
    @pytest.mark.parametrize("lens", _LENSES)
    def test_unbending_undoes_the_lens_up_to_the_corners(self, lens: float) -> None:
        pixels = _corners_and_edges()
        assert np.abs(bend(unbend(pixels, lens, _W), lens, _W) - pixels).max() < 1e-3

    def test_a_positive_lens_pushes_the_edges_outwards_and_leaves_the_centre(self) -> None:
        bent = bend(np.array([[0.0, 0.0], [320.0, 0.0]]), 0.1, _W)
        assert bent == pytest.approx(np.array([[0.0, 0.0], [328.0, 0.0]]))  # 320 (1 + 0.1 * 0.5²)

    def test_its_jacobian_is_the_measured_one(self) -> None:
        pixels, step = _corners_and_edges(), 1e-3
        measured = np.stack([(bend(pixels + e, 0.1, _W) - bend(pixels - e, 0.1, _W)) / (2 * step)
                             for e in np.eye(2) * step], axis=-1)
        assert bend_jacobian(pixels, 0.1, _W) == pytest.approx(measured, abs=1e-6)


class TestProject:
    def test_a_point_lands_where_a_pinhole_camera_puts_it(self) -> None:
        level = np.array([[[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]]])  # looking across the court, not down
        views = CameraViews(level, np.array([640.0]), np.array([14.0, -10.0, 5.0]), 0.0, SIZE)
        pixels, in_front = project(views, np.array([[16.0, 10.0, 0.0]]))  # 2 m right, 5 m below, 20 m away
        assert in_front.all() and pixels[0, 0] == pytest.approx([_W / 2 + 64, _H / 2 + 160])

    def test_what_is_behind_the_camera_is_not_in_front(self) -> None:
        views = panning_camera(5)
        _, in_front = project(views, np.array([[14.0, 7.5, 0.0], [14.0, -40.0, 0.0]]))
        assert in_front[:, 0].all() and not in_front[:, 1].any()

    def test_the_lens_does_not_fold_what_is_far_aside_back_into_the_picture(self) -> None:
        """The radial term is only a lens near the picture: 75 degrees aside, it would bring a point back."""
        level = np.array([[[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]]])
        views = CameraViews(level, np.array([640.0]), np.array([14.0, -10.0, 5.0]), -0.08, SIZE)
        aside = np.array([[14 + 20 * np.tan(np.radians(74)), 10.0, 5.0]])
        assert abs(bend(np.array([[640 * np.tan(np.radians(74)), 0.0]]), -0.08, _W)[0, 0]) < _W / 2  # it would
        assert not project(views, aside)[1].any()


class TestImageToCourt:
    @pytest.mark.parametrize("lens", _LENSES)
    def test_every_visible_point_of_the_floor_comes_back_to_its_place(self, lens: float) -> None:
        views = panning_camera(9, lens=lens)
        court = np.stack(np.meshgrid(np.arange(0, 28.1, 0.5), np.arange(0, 15.1, 0.5)), -1).reshape(-1, 2)
        pixels, in_front = project(views, np.column_stack([court, np.zeros(len(court))]))
        for matrix, px, front in zip(image_to_court(views), pixels, in_front, strict=True):
            seen = front & (px >= 0).all(axis=1) & (px <= SIZE).all(axis=1)
            back = np.column_stack([px[seen], np.ones(seen.sum())]) @ matrix.T
            error_m = np.linalg.norm(back[:, :2] / back[:, 2:] - court[seen], axis=1)
            assert seen.sum() > 200 and error_m.mean() < 0.07 and np.percentile(error_m, 95) < 0.2

    def test_a_view_that_does_not_see_the_court_still_gets_the_plane_of_the_floor(self) -> None:
        aside = panning_camera(3)
        stands = CameraViews(np.stack([np.array([[0, -1.0, 0], [0, 0, -1.0], [1.0, 0, 0]])]),  # along the sideline
                             np.array([640.0]), aside.position + [40.0, 0, 0], 0.0, SIZE)
        matrix = image_to_court(stands)[0]
        assert np.isfinite(matrix).all() and abs(np.linalg.det(matrix)) > 0

    @pytest.mark.parametrize("lens", [0.0, 0.02])
    def test_the_horizon_may_go_through_the_first_corner_of_the_picture_regression(self, lens: float) -> None:
        """Review of #192: there the last term of the matrix is 0, and it was divided by it."""
        down, ahead = np.array([_H / 2, _W]) / np.hypot(_H / 2, _W)  # half a picture below the horizon
        tilted = np.array([[[1.0, 0, 0], [0, -down, -ahead], [0, ahead, -down]]])
        views = CameraViews(tilted, np.array([float(_W)]), np.array([14.0, -9.0, 5.5]), lens, SIZE)
        pixels, _ = project(views, np.array([[14.0, 7.5, 0.0], [10.0, 3.0, 0.0]]))
        back = np.column_stack([pixels[0], np.ones(2)]) @ image_to_court(views)[0].T
        assert back[:, :2] / back[:, 2:] == pytest.approx(np.array([[14.0, 7.5], [10.0, 3.0]]), abs=0.1 if lens else 1e-6)


class TestToFloor:
    """Where someone stands, from the pixel of their feet: exact, unlike a homography, whatever the lens (#20)."""

    @pytest.mark.parametrize("lens", _LENSES)
    def test_every_visible_point_of_the_floor_comes_back_to_its_place(self, lens: float) -> None:
        views = panning_camera(9, lens=lens)
        court = np.stack(np.meshgrid(np.arange(0, 28.1, 0.5), np.arange(0, 15.1, 0.5)), -1).reshape(-1, 2)
        pixels, in_front = project(views, np.column_stack([court, np.zeros(len(court))]))
        for i, (px, front) in enumerate(zip(pixels, in_front, strict=True)):
            seen = front & (px >= 0).all(axis=1) & (px <= SIZE).all(axis=1)
            assert seen.sum() > 200 and np.abs(to_floor(views.take([i]), px[seen]) - court[seen]).max() < 1e-3

    def test_each_pixel_may_be_seen_by_a_view_of_its_own(self) -> None:
        """Those of a match, at once: everyone in every frame."""
        views, there = panning_camera(9, lens=0.02), np.array([[14.0, 7.5], [10.0, 3.0]])
        pixels, _ = project(views, np.column_stack([there, np.zeros(2)]))
        rows = np.repeat(np.arange(9), 2)
        assert to_floor(views.take(rows), pixels.reshape(-1, 2)) == pytest.approx(np.tile(there, (9, 1)), abs=1e-3)

    def test_at_the_horizon_and_above_it_there_is_no_floor(self) -> None:
        """A homography mirrors what is above onto the floor behind the camera."""
        level = np.array([[[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]]])
        views = CameraViews(level, np.array([640.0]), np.array([14.0, -10.0, 5.0]), 0.0, SIZE)
        floor = to_floor(views, np.array([[_W / 2, _H / 2], [_W / 2, 10.0], [_W / 2, _H / 2 + 160]]))
        assert np.isnan(floor[:2]).all() and floor[2] == pytest.approx([14.0, 10.0])  # 5 m below at 1 in 4: 20 m away


class TestPickingViews:
    def test_spread_ones_cover_the_whole_pan_and_begin_in_the_middle(self) -> None:
        views = panning_camera(30)
        picked = spread_views(views, 5)
        pan = views.rotations[:, 2, 0]
        assert len(set(picked)) == 5 and np.ptp(pan[picked]) == pytest.approx(np.ptp(pan), rel=0.1)
        assert abs(pan[picked[0]] - np.median(pan)) < 0.25 * np.ptp(pan)

    def test_never_more_than_there_are_and_none_twice(self) -> None:
        assert sorted(spread_views(panning_camera(3), 10)) == [0, 1, 2]  # the first and the last look the same way

    def test_the_closest_ones_look_the_same_way_with_the_same_zoom(self) -> None:
        views = panning_camera(30)
        assert closest_views(views, views.take([12]), 3)[0] == 12
        assert set(closest_views(views, views.take([12]), 3)) <= {10, 11, 12, 13, 14}


class TestMoved:
    def test_a_step_turns_and_zooms_each_view_and_moves_what_they_share(self) -> None:
        views = panning_camera(2)
        step = np.zeros(4 * 2 + 6)
        step[3], step[4:7] = np.log(1.1), [0.0, 0.02, 0.0]
        step[8:11], step[11] = [0.5, -0.5, 0.25], 0.03
        moved = views.moved(step)
        assert moved.focals == pytest.approx(views.focals * [1.1, 1.0])
        assert moved.rotations[0] == pytest.approx(views.rotations[0])
        assert np.degrees(np.arccos(moved.rotations[1][2] @ views.rotations[1][2])) == pytest.approx(np.degrees(0.02))
        assert moved.rotations[1] @ moved.rotations[1].T == pytest.approx(np.eye(3))
        assert moved.position == pytest.approx(views.position + [0.5, -0.5, 0.25]) and moved.lens == pytest.approx(0.03)

    def test_a_huge_zoom_step_is_held_back(self) -> None:
        views = panning_camera(1)
        step = np.zeros(4 + 6)
        step[3] = 9.0
        assert views.moved(step).focals[0] < 2 * views.focals[0]
