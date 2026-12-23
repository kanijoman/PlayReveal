"""Unit tests for the court keypoint check (playreveal/evaluation/court_check.py + consistency).

The regression frames are real. Keyframe 96 (CVAT, 0-based) of bfl-zamora-1 as annotated before the
fix, with `m_c` ~170 px off the line `cc_b`-`cc_t` and `3p_r_c` (arc apex) ~30 px off. And three
frames of the web page (#185, bench numbering, 2552 x 1394): claret-tgn-1 1040 (some node off: the
court drawn misses the painted lines) and coruna-valencia-1 344 and 115 (right, but central).
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from playreveal.court.landmarks import COURT_LANDMARKS
from playreveal.court.models import COURT_LENGTH_M, COURT_WIDTH_M
from playreveal.evaluation.consistency import keypoint_warnings
from playreveal.evaluation.court_check import NodeCheck, check_nodes, deviating_landmarks

_THRESHOLD = 20.0  # PreannotationConfig default: well-annotated frames of the bench stay under ~13 px
_NOISE = 3.0  # PreannotationConfig.court_click_noise_px

_REAL_BAD_FRAME = {
    "c_br": (1790.7, 570.6), "c_tr": (1039.9, 368.3), "m_bl": (230.4, 866.6), "m_br": (171.3, 450.8),
    "m_c": (363.7, 614.8), "cc_b": (196.9, 628.1), "cc_t": (182.8, 541.4), "ft_r_b": (1016.3, 531.0),
    "ft_r_t": (845.0, 455.7), "ln_r_bb": (1436.0, 471.6), "ln_r_bt": (1208.1, 408.7),
    "3p_r_b": (1710.5, 550.1), "3p_r_t": (1068.3, 384.4), "3p_r_c": (753.9, 545.4),
}
_CLARET_1040 = {"ln_l_bb": (206.0, 1111.0), "3p_l_c": (1773.0, 1083.0), "ft_l_t": (1486.0, 969.0),
                "ft_l_c": (1308.0, 1074.0), "c_tl": (1020.0, 832.0)}
_CORUNA_344 = {"ft_r_t": (2356.0, 681.0), "ft_l_t": (187.0, 684.0), "cc_t": (1272.0, 703.0),
               "cc_b": (1274.0, 880.0), "3p_l_c": (429.0, 783.0)}
_CORUNA_115 = {"ft_l_t": (113.0, 678.0), "ft_r_t": (2276.0, 658.0), "cc_b": (1212.0, 873.0),
               "cc_t": (1209.0, 690.0), "m_bl": (1217.0, 1391.0)}


def _to_image(court_points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Pixels of court points (m) in a synthetic 1280x720 view of the whole court."""
    court = np.float32([[0, 0], [COURT_LENGTH_M, 0], [COURT_LENGTH_M, COURT_WIDTH_M], [0, COURT_WIDTH_M]])
    image = np.float32([[60, 680], [1220, 680], [900, 200], [380, 200]])
    matrix = cv2.getPerspectiveTransform(court, image)
    projected = cv2.perspectiveTransform(np.float32([[p] for p in court_points]), matrix)[:, 0, :]
    return [(float(u), float(v)) for u, v in projected]


def _truth() -> dict[str, tuple[float, float]]:
    pixels = _to_image([(lm.x_m, lm.y_m) for lm in COURT_LANDMARKS])
    return {lm.id: pixel for lm, pixel in zip(COURT_LANDMARKS, pixels, strict=True)}


_ELEVEN = ("c_bl", "c_br", "c_tr", "c_tl", "m_bl", "m_br", "cc_b", "cc_t", "ft_l_b", "ft_l_t", "ln_l_bb")


class TestDeviatingLandmarks:
    def test_the_real_misplaced_centre_and_arc_apex_are_found_and_nothing_else(self) -> None:
        """Regression: nothing flagged these at import; the fit per keyframe was computed by hand."""
        found = dict(deviating_landmarks(_REAL_BAD_FRAME, threshold_px=_THRESHOLD))
        assert set(found) == {"m_c", "3p_r_c"}
        assert found["m_c"] > 100 and found["3p_r_c"] > _THRESHOLD

    def test_a_node_moved_by_60_px_is_the_only_one_flagged_with_about_that_deviation(self) -> None:
        truth = _truth()
        placed = {k: truth[k] for k in _ELEVEN}
        placed["cc_t"] = (placed["cc_t"][0] + 60, placed["cc_t"][1])
        ((name, deviation),) = deviating_landmarks(placed, threshold_px=_THRESHOLD)
        assert name == "cc_t" and deviation == pytest.approx(60, abs=2)

    def test_clicking_noise_within_the_threshold_flags_nothing(self) -> None:
        rng = np.random.default_rng(7)
        truth = _truth()
        placed = {k: (truth[k][0] + rng.normal(0, 3), truth[k][1] + rng.normal(0, 3)) for k in _ELEVEN}
        assert deviating_landmarks(placed, threshold_px=_THRESHOLD) == []

    @pytest.mark.parametrize("count", [0, 3, 4])
    def test_too_few_nodes_cannot_be_checked(self, count: int) -> None:
        truth = _truth()
        placed = {k: truth[k] for k in _ELEVEN[:count]}
        if placed:
            placed[_ELEVEN[count - 1]] = (0.0, 0.0)  # a wild node cannot be told apart from an exact fit
        assert deviating_landmarks(placed, threshold_px=_THRESHOLD) == []

    def test_collinear_nodes_are_not_flagged_regression(self) -> None:
        """Regression: casablanca-manresa-1 frame 99 (bench) was well annotated but cc_b got 1574 px.

        Four of its five nodes lie on the half-court line (x = 14 m): no homography is defined by
        them, so the fit was free along that line and its residuals meant nothing.
        """
        frame_99 = {"m_br": (1335.5, 532.5), "m_c": (1214.1, 911.2), "cc_b": (1166.1, 1057.3),
                    "cc_t": (1248.7, 792.5), "3p_r_c": (2545.4, 953.9)}
        assert deviating_landmarks(frame_99, threshold_px=_THRESHOLD) == []

    @pytest.mark.parametrize("others", [
        ("3p_l_c", "3p_l_t", "c_tl", "cc_b", "cc_t", "ft_l_t", "ln_l_bt", "m_br", "m_c"),  # claret's
        ("c_bl", "c_tl", "m_br", "ft_l_b", "ft_l_t", "cc_b", "m_c", "cc_t"),
    ])
    def test_a_node_moved_along_its_own_line_is_found_regression(self, others: tuple[str, ...]) -> None:
        """Regression (#183): claret-tgn-1 (CVAT 75) had the near half-court node on the crossing
        with the volleyball touchline, 3 m inside the court. Fitting every node by least squares
        spread that error over the others: it either flagged nothing or blamed nodes that were right."""
        truth = _truth()
        placed = {k: truth[k] for k in others}
        volleyball_crossing, near_half_court = _to_image([(14.0, 3.0), (14.0, 0.0)])
        placed["m_bl"] = volleyball_crossing
        ((name, deviation),) = deviating_landmarks(placed, threshold_px=_THRESHOLD)
        assert name == "m_bl"
        assert deviation == pytest.approx(np.hypot(*np.subtract(volleyball_crossing, near_half_court)), abs=1)

    def test_with_five_nodes_and_one_off_the_wrong_one_cannot_be_told_apart(self) -> None:
        """Any 4 of 5 nodes fit a court exactly: blaming one of them would be a guess."""
        truth = _truth()
        placed = {k: truth[k] for k in ("c_bl", "c_tl", "c_br", "c_tr", "m_c")}
        placed["m_c"] = (placed["m_c"][0] + 50, placed["m_c"][1])
        assert deviating_landmarks(placed, threshold_px=_THRESHOLD) == []

    def test_the_result_is_deterministic_and_does_not_depend_on_node_order(self) -> None:
        def rounded(found: list[tuple[str, float]]) -> list[tuple[str, float]]:
            return sorted((name, round(dev, 3)) for name, dev in found)

        first = rounded(deviating_landmarks(_REAL_BAD_FRAME, threshold_px=_THRESHOLD))
        reversed_order = dict(reversed(list(_REAL_BAD_FRAME.items())))
        assert rounded(deviating_landmarks(reversed_order, threshold_px=_THRESHOLD)) == first
        assert rounded(deviating_landmarks(_REAL_BAD_FRAME, threshold_px=_THRESHOLD)) == first


class TestCheckNodes:
    """Whether the nodes agree, which deviate and which no other node checks (#185)."""

    @staticmethod
    def _check(placed: dict[str, tuple[float, float]]) -> NodeCheck:
        return check_nodes(placed, threshold_px=_THRESHOLD, click_noise_px=_NOISE)

    @pytest.mark.parametrize("frame", [_CLARET_1040, _CORUNA_344], ids=["claret-tgn-1 1040", "coruna-valencia-1 344"])
    def test_five_nodes_no_four_of_which_place_the_fifth_do_not_agree_regression(
        self, frame: dict[str, tuple[float, float]]
    ) -> None:
        """Regression (#185): the page said both frames agreed. No four of their five nodes fix a court
        that puts the fifth within the threshold, so nothing could be told; the least-squares fit of
        all five, with 2 degrees of freedom left, had small residuals all the same."""
        nodes = self._check(frame)
        assert nodes.agreed is False and nodes.deviating == [] and nodes.unchecked == []

    def test_nodes_the_others_cannot_place_are_unchecked_regression(self) -> None:
        """Regression (#185): coruna-valencia-1 frame 115, the jump ball. The others put cc_t within a
        few px, so the five agree; but without m_bl the other four sit around the centre circle and
        leave it free along the half-court line, and without a free-throw end three of the others lie
        on that line. The page said they agreed with nothing checking them."""
        nodes = self._check(_CORUNA_115)
        assert nodes.agreed is True and nodes.deviating == []
        assert nodes.unchecked == ["cc_b", "ft_l_t", "ft_r_t", "m_bl"]

    def test_the_corners_place_the_centre_but_nothing_places_a_corner(self) -> None:
        """Both diagonals cross at the centre: without one corner, the opposite two and the centre lie
        on a diagonal, and the remaining nodes fix no court."""
        truth = _truth()
        nodes = self._check({k: truth[k] for k in ("c_bl", "c_br", "c_tr", "c_tl", "m_c")})
        assert nodes.agreed is True and nodes.unchecked == ["c_bl", "c_br", "c_tl", "c_tr"]

    def test_well_spread_nodes_all_check_each_other(self) -> None:
        rng = np.random.default_rng(3)
        placed = {k: (u + rng.normal(0, 2), v + rng.normal(0, 2)) for k, (u, v) in _truth().items()}
        nodes = self._check(placed)
        assert nodes.agreed is True and nodes.deviating == [] and nodes.unchecked == []

    def test_a_node_off_is_named_as_by_deviating_landmarks(self) -> None:
        nodes = self._check(_REAL_BAD_FRAME)
        assert nodes.agreed is True
        assert nodes.deviating == deviating_landmarks(_REAL_BAD_FRAME, threshold_px=_THRESHOLD)
        assert not {"m_c", "3p_r_c"} & set(nodes.unchecked)  # a node off is named, not left unchecked

    @pytest.mark.parametrize("count", [0, 3, 4])
    def test_four_nodes_or_fewer_check_nothing(self, count: int) -> None:
        truth = _truth()
        nodes = self._check({k: truth[k] for k in _ELEVEN[:count]})
        assert nodes.agreed is None and nodes.deviating == [] and nodes.unchecked == []

    def test_nodes_on_one_line_check_nothing(self) -> None:
        frame_99 = {"m_br": (1335.5, 532.5), "m_c": (1214.1, 911.2), "cc_b": (1166.1, 1057.3),
                    "cc_t": (1248.7, 792.5), "3p_r_c": (2545.4, 953.9)}  # casablanca-manresa-1, see above
        assert self._check(frame_99).agreed is None

    def test_noisier_clicks_leave_more_nodes_unchecked(self) -> None:
        truth = _truth()
        placed = {k: truth[k] for k in _ELEVEN}
        careful = check_nodes(placed, threshold_px=_THRESHOLD, click_noise_px=_NOISE).unchecked
        sloppy = check_nodes(placed, threshold_px=_THRESHOLD, click_noise_px=4 * _NOISE).unchecked
        assert set(careful) < set(sloppy)

    def test_a_node_left_out_of_the_agreement_but_near_it_is_checked_too_regression(self) -> None:
        """c_tr was out of the largest agreement, came under the threshold with the court of the others,
        and nobody said that those others place it only within 23 px (review of PR #190)."""
        placed = {"m_c": (639.7, 347.2), "c_tr": (910.4, 229.4), "ln_l_bb": (214.7, 417.4), "ft_r_c": (842.4, 347.2),
                  "cc_t": (636.4, 308.0), "ft_r_t": (826.7, 290.2), "3p_l_c": (492.6, 359.3), "3p_r_c": (785.6, 353.3)}
        found = check_nodes(placed, threshold_px=_THRESHOLD, click_noise_px=_NOISE)
        assert found.agreed and found.deviating == [] and found.unchecked == ["c_tr", "ln_l_bb"]

    def test_the_result_does_not_depend_on_node_order(self) -> None:
        reversed_order = dict(reversed(list(_CORUNA_115.items())))
        assert self._check(reversed_order) == self._check(_CORUNA_115)


class TestKeypointWarnings:
    def test_a_deviated_node_is_named_with_both_frame_numberings(self) -> None:
        (warning,) = keypoint_warnings({97: _REAL_BAD_FRAME}, deviation_px=_THRESHOLD)
        assert "fotograma 97 (CVAT 96)" in warning and "m_c" in warning and "3p_r_c" in warning

    def test_keyframes_with_fewer_than_four_nodes_are_listed_in_one_warning(self) -> None:
        truth = _truth()
        keypoints = {78: {"c_tr": truth["c_tr"]}, 167: {k: truth[k] for k in _ELEVEN[:3]},
                     77: {k: truth[k] for k in _ELEVEN}, 90: {k: truth[k] for k in _ELEVEN[:4]}}
        (warning,) = keypoint_warnings(keypoints, deviation_px=_THRESHOLD)
        assert "78 (1" in warning and "167 (3" in warning
        assert "90" not in warning and "77 (" not in warning  # 4+ nodes are not "too few"

    def test_consistent_keypoints_have_no_warnings(self) -> None:
        truth = _truth()
        assert keypoint_warnings({5: {k: truth[k] for k in _ELEVEN}}, deviation_px=_THRESHOLD) == []
        assert keypoint_warnings({}, deviation_px=_THRESHOLD) == []
