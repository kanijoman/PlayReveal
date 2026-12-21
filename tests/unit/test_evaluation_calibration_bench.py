"""Per-frame calibration on the bench (#20): anchors from annotated landmarks, propagation, prediction.

The sequences are windows over a textured canvas moved by a known camera (see test_court_propagation),
so the annotated landmarks of every frame are the true court points seen through that camera.
"""

from __future__ import annotations

import numpy as np
import pytest

from playreveal.config import CourtTrackingConfig
from playreveal.court.landmarks import COURT_LANDMARKS
from playreveal.evaluation.calibration_bench import (
    anchor_matrix,
    find_cuts,
    frame_errors,
    predict_clip,
)
from playreveal.evaluation.metrics import reprojection_scores
from tests.unit.test_court_propagation import _H, _W, _canvas, _frame, _truth

_CFG = CourtTrackingConfig()
Keypoints = dict[int, dict[str, tuple[float, float]]]


def _seen(t: int, *, scale: float = 1.0) -> dict[str, tuple[float, float]]:
    """Landmarks that fall inside the frame of camera step *t*, in pixels of a frame *scale* times larger."""
    to_pixels = np.linalg.inv(_truth(t))
    out = {}
    for lm in COURT_LANDMARKS:
        u, v, w = to_pixels @ np.array([lm.x_m, lm.y_m, 1.0])
        if 0 <= u / w < _W and 0 <= v / w < _H:
            out[lm.id] = (u / w * scale, v / w * scale)
    return out



def _error(prediction: dict[int, np.ndarray], keypoints: Keypoints) -> float:
    scores = reprojection_scores(keypoints, prediction)
    assert scores is not None and scores.mean_m is not None
    return scores.mean_m


class TestAnchorMatrix:
    def test_four_landmarks_give_the_court_of_that_frame(self) -> None:
        points = _seen(0)
        matrix = anchor_matrix(points, _CFG)
        assert matrix is not None
        for lid, (u, v) in points.items():
            lm = next(item for item in COURT_LANDMARKS if item.id == lid)
            x, y, w = matrix @ np.array([u, v, 1.0])
            assert (x / w, y / w) == pytest.approx((lm.x_m, lm.y_m), abs=1e-6)

    @pytest.mark.parametrize("ids", [(), ("c_bl",), ("c_bl", "ft_l_b", "ln_l_bb")])
    def test_fewer_than_four_landmarks_are_not_an_anchor(self, ids: tuple[str, ...]) -> None:
        points = _seen(0)
        assert anchor_matrix({k: points[k] for k in ids}, _CFG) is None

    def test_three_landmarks_on_a_line_and_one_off_it_are_not_an_anchor_regression(self) -> None:
        """domusa-caceres-1 annotates ln_l_bb, ln_l_bt, 3p_l_t (all on the left baseline) and 3p_r_c:
        four points, but the homography is free along that line, so it extrapolated 5 m off."""
        to_pixels = np.linalg.inv(_truth(0))
        court = {"ln_l_bb": (0.0, 5.05), "ln_l_bt": (0.0, 9.95), "3p_l_t": (0.0, 14.1), "3p_r_c": (19.7, 7.5)}
        points = {k: tuple((to_pixels @ np.array([x, y, 1.0]))[:2] / (to_pixels @ np.array([x, y, 1.0]))[2])
                  for k, (x, y) in court.items()}
        assert anchor_matrix(points, _CFG) is None

    def test_a_good_quad_among_many_landmarks_is_enough(self) -> None:
        """Most of the landmarks may be on a line as long as four are spread over the court."""
        points = _seen(0)
        assert len(points) >= 8 and anchor_matrix(points, _CFG) is not None

    def test_landmarks_on_one_line_are_not_an_anchor(self) -> None:
        to_pixels = np.linalg.inv(_truth(0))
        baseline = {"c_bl": (0.0, 0.0), "3p_l_b": (0.0, 0.9), "ln_l_bb": (0.0, 5.05), "ln_l_bt": (0.0, 9.95)}
        line = {k: tuple((to_pixels @ np.array([x, y, 1.0]))[:2] / (to_pixels @ np.array([x, y, 1.0]))[2])
                for k, (x, y) in baseline.items()}
        assert anchor_matrix(line, _CFG) is None  # four points, all on the baseline


class TestFindCuts:
    def test_it_returns_the_first_frame_of_each_new_shot(self) -> None:
        canvas = _canvas(1)
        dark = np.full((_H, _W), 30, np.uint8)
        grays = [_frame(canvas, t) for t in range(4)] + [dark] * 3
        assert find_cuts(grays, _CFG) == [5]

    def test_a_single_shot_has_no_cuts(self) -> None:
        canvas = _canvas(2)
        assert find_cuts([_frame(canvas, t) for t in range(5)], _CFG) == []


class TestPredictClip:
    def _clip(self, n: int = 12) -> tuple[list[np.ndarray], Keypoints]:
        canvas = _canvas(3)
        grays = [_frame(canvas, t, players=3) for t in range(n)]
        keypoints = {t + 1: _seen(t) for t in (0, 3, 6, 9) if len(_seen(t)) >= 1}
        return grays, keypoints

    def test_one_anchor_registers_the_court_on_the_other_annotated_frames(self) -> None:
        grays, keypoints = self._clip()
        result = predict_clip(grays, keypoints, scale=1.0, cfg=_CFG)
        assert len(result.anchors) == 1
        assert set(keypoints) - set(result.anchors) <= set(result.homographies)
        tested = {f: kp for f, kp in keypoints.items() if f not in result.anchors}
        assert _error(result.homographies, tested) < 0.05

    def test_the_anchor_is_the_annotated_frame_with_most_landmarks_and_is_not_scored(self) -> None:
        grays, keypoints = self._clip()
        result = predict_clip(grays, keypoints, scale=1.0, cfg=_CFG)
        best = max(keypoints, key=lambda f: len(keypoints[f]))
        assert result.anchors == (best,) and best not in result.homographies

    def test_frames_without_a_trusted_chain_get_no_homography_instead_of_a_wrong_one_regression(self) -> None:
        """The second shot has nothing in common with the first and no annotation to start from."""
        canvas, other = _canvas(4), _canvas(55)
        grays = [_frame(canvas, t) for t in range(6)] + [_frame(other, t) for t in range(6)]
        result = predict_clip(grays, {1: _seen(0), 2: _seen(1)}, scale=1.0, cfg=_CFG)
        assert max(result.homographies) <= 6 and result.uncovered == ()

    def test_an_unreachable_annotated_frame_is_reported_and_asks_for_its_own_anchor(self) -> None:
        canvas, other = _canvas(5), _canvas(56)
        grays = [_frame(canvas, t) for t in range(6)] + [_frame(other, t) for t in range(6)]
        keypoints = {1: _seen(0), 2: _seen(1), 7: _seen(0), 8: _seen(1)}
        result = predict_clip(grays, keypoints, scale=1.0, cfg=_CFG)
        assert len(result.anchors) == 2 and set(result.homographies) >= {2, 8}

    def test_annotated_frames_that_determine_no_homography_cannot_anchor(self) -> None:
        grays, _ = self._clip()
        thin = {1: dict(list(_seen(0).items())[:3]), 4: dict(list(_seen(3).items())[:2])}
        result = predict_clip(grays, thin, scale=1.0, cfg=_CFG)
        assert result.anchors == () and result.homographies == {} and result.uncovered == (1, 4)

    def test_a_cut_splits_the_clip_in_shots_each_with_its_own_anchor(self) -> None:
        canvas = _canvas(6)
        dark = np.full((_H, _W), 30, np.uint8)
        grays = [_frame(canvas, t) for t in range(5)] + [dark] * 3
        result = predict_clip(grays, {1: _seen(0), 3: _seen(2)}, scale=1.0, cfg=_CFG)
        assert result.cuts == (6,) and max(result.homographies) <= 5

    def test_frames_at_a_larger_resolution_are_followed_and_reported_in_their_own_pixels(self) -> None:
        canvas = _canvas(7)
        grays = [_frame(canvas, t, players=2) for t in range(10)]  # analysed at 640 px
        keypoints = {t + 1: _seen(t, scale=2.0) for t in (0, 4, 8)}  # annotated on a 1280 px video
        result = predict_clip(grays, keypoints, scale=0.5, cfg=_CFG)
        tested = {f: kp for f, kp in keypoints.items() if f not in result.anchors}
        assert tested and _error(result.homographies, tested) < 0.1

    def test_no_annotation_no_prediction(self) -> None:
        grays, _ = self._clip(4)
        result = predict_clip(grays, {}, scale=1.0, cfg=_CFG)
        assert result.anchors == () and result.homographies == {}

    def test_it_is_deterministic(self) -> None:
        grays, keypoints = self._clip()
        a, b = (predict_clip(grays, keypoints, scale=1.0, cfg=_CFG) for _ in range(2))
        assert a.anchors == b.anchors and all(np.array_equal(a.homographies[k], b.homographies[k]) for k in a.homographies)


class TestFrameErrors:
    def test_each_scored_frame_reports_its_distance_to_the_anchor_and_its_error(self) -> None:
        canvas = _canvas(8)
        grays = [_frame(canvas, t, players=2) for t in range(10)]
        keypoints = {t + 1: _seen(t) for t in (0, 4, 8)}
        result = predict_clip(grays, keypoints, scale=1.0, cfg=_CFG)
        rows = frame_errors(keypoints, result)
        anchor = result.anchors[0]
        assert [r.frame for r in rows] == sorted(set(keypoints) - {anchor})
        assert all(r.anchor_distance == abs(r.frame - anchor) and r.landmarks == len(keypoints[r.frame]) for r in rows)
        assert all(r.error_m is not None and r.error_m < 0.1 for r in rows)

    def test_a_frame_the_chain_did_not_reach_has_no_error_instead_of_a_zero(self) -> None:
        canvas, other = _canvas(9), _canvas(57)
        grays = [_frame(canvas, t) for t in range(5)] + [_frame(other, t) for t in range(5)]
        thin = dict(list(_seen(0).items())[:2])
        keypoints = {1: _seen(0), 8: thin}
        rows = frame_errors(keypoints, predict_clip(grays, keypoints, scale=1.0, cfg=_CFG))
        assert [(r.frame, r.error_m) for r in rows] == [(8, None)]
