"""Unit tests for the court skeleton draft: template, point projection and the CVAT track patch.

Ground truth comes from a known perspective: all 26 landmarks projected through it, so a draft
built from 4 of them must recover the other 22 (the state a real annotator produces).
"""

from __future__ import annotations

import copy
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from playreveal.court.homography import InsufficientControlPointsError
from playreveal.court.landmarks import COURT_LANDMARKS, LANDMARKS_BY_ID
from playreveal.court.models import COURT_LENGTH_M, COURT_WIDTH_M
from playreveal.evaluation.court_draft import complete_court_points
from playreveal.evaluation.cvat import cvat_labels
from playreveal.evaluation.cvat_court import draft_court_track
from playreveal.evaluation.cvat_template import COURT_EDGES, NODE_NAMES

_W, _H = 1280, 720
_CORNERS = ("c_bl", "c_br", "c_tr", "c_tl")
_LEFT_HALF = ("c_bl", "c_tl", "m_bl", "m_br")  # all inside a 700 px wide image
_NARROW = 700


def _truth(pan: float = 0.0) -> dict[str, tuple[float, float]]:
    """Every landmark through a broadcast-like perspective (far touchline narrower), panned *pan* px."""
    import cv2

    court = np.float32([[0, 0], [COURT_LENGTH_M, 0], [COURT_LENGTH_M, COURT_WIDTH_M], [0, COURT_WIDTH_M]])
    image = np.float32([[60, 680], [1220, 680], [900, 200], [380, 200]])
    matrix = cv2.getPerspectiveTransform(court, image)
    points = np.float32([[[lm.x_m, lm.y_m]] for lm in COURT_LANDMARKS])
    projected = cv2.perspectiveTransform(points, matrix)[:, 0, :]
    return {lm.id: (float(u) + pan, float(v)) for lm, (u, v) in zip(COURT_LANDMARKS, projected, strict=True)}


class TestTemplate:
    def test_every_edge_joins_two_landmarks_along_a_straight_court_line(self) -> None:
        assert len(set(map(frozenset, COURT_EDGES))) == len(COURT_EDGES)
        for a, b in COURT_EDGES:
            la, lb = LANDMARKS_BY_ID[a], LANDMARKS_BY_ID[b]
            assert la.x_m == pytest.approx(lb.x_m) or la.y_m == pytest.approx(lb.y_m), (a, b)

    def test_the_skeleton_svg_draws_the_lines_and_keeps_every_node(self) -> None:
        court = next(label for label in cvat_labels() if label["name"] == "court")
        root = ET.fromstring(f"<svg>{court['svg']}</svg>")
        edges = [e for e in root if e.get("data-type") == "edge"]
        nodes = [n for n in root if n.get("data-type") == "element node"]
        assert len(edges) == len(COURT_EDGES) and len(nodes) == len(COURT_LANDMARKS)
        node_ids = {n.get("data-node-id") for n in nodes}
        assert all(e.get("data-node-from") in node_ids and e.get("data-node-to") in node_ids for e in edges)
        assert [n.get("data-label-name") for n in nodes] == [NODE_NAMES[lm.id] for lm in COURT_LANDMARKS]


class TestCompleteCourtPoints:
    def test_four_corners_recover_every_other_landmark(self) -> None:
        truth = _truth()
        drafted = complete_court_points({k: truth[k] for k in _CORNERS}, width=_W, height=_H)
        assert set(drafted) == set(truth) - set(_CORNERS)
        for name, (u, v) in drafted.items():
            assert (u, v) == pytest.approx(truth[name], abs=0.05)

    def test_landmarks_that_fall_outside_the_image_are_not_drafted(self) -> None:
        truth = _truth()
        drafted = complete_court_points({k: truth[k] for k in _LEFT_HALF}, width=_NARROW, height=_H)
        inside = {n for n, (u, v) in truth.items() if 0 <= u < _NARROW and 0 <= v < _H}
        assert set(drafted) == inside - set(_LEFT_HALF)
        assert inside != set(truth)  # something really falls outside

    def test_fewer_than_four_or_collinear_points_cannot_make_a_draft(self) -> None:
        truth = _truth()
        with pytest.raises(InsufficientControlPointsError):
            complete_court_points({k: truth[k] for k in _CORNERS[:3]}, width=_W, height=_H)
        line = ("c_bl", "3p_l_b", "ln_l_bb", "ln_l_bt")  # all on the baseline x = 0
        with pytest.raises(InsufficientControlPointsError):
            complete_court_points({k: truth[k] for k in line}, width=_W, height=_H)

    def test_three_collinear_points_and_one_more_do_not_determine_a_homography(self) -> None:
        """Regression: only "all collinear" was rejected, and this set drafts nonsense."""
        truth = _truth()
        three_on_a_line = ("c_bl", "m_bl", "c_br", "c_tl")  # the first three are on y = 0
        with pytest.raises(InsufficientControlPointsError):
            complete_court_points({k: truth[k] for k in three_on_a_line}, width=_W, height=_H)

    def test_a_collinear_trio_is_fine_when_the_whole_set_still_determines_the_fit(self) -> None:
        truth = _truth()
        five = (*_CORNERS, "m_bl")  # m_bl is collinear with c_bl and c_br, but the corners fix it
        drafted = complete_court_points({k: truth[k] for k in five}, width=_W, height=_H)
        assert drafted["m_c"] == pytest.approx(truth["m_c"], abs=0.05)


_IDS = {i + 100: lm.id for i, lm in enumerate(COURT_LANDMARKS)}
_LABEL = {name: i for i, name in _IDS.items()}


def _shape(frame: int, point: tuple[float, float] | None) -> dict:
    return {"type": "points", "frame": frame, "occluded": False, "outside": point is None, "z_order": 0,
            "rotation": 0.0, "points": list(point) if point else [0.0, 0.0], "attributes": []}


def _track(keyframes: dict[int, dict[str, tuple[float, float] | None]]) -> dict:
    """A court skeleton track as CVAT returns it: one element per node with a shape per keyframe."""
    names = sorted({n for placed in keyframes.values() for n in placed})
    elements = [{"label_id": _LABEL[n], "frame": min(keyframes), "group": 0, "source": "manual",
                 "attributes": [], "shapes": [_shape(f, p[n]) for f, p in sorted(keyframes.items()) if n in p]}
                for n in names]
    return {"id": 7, "frame": min(keyframes), "label_id": 1, "group": 0, "source": "manual", "attributes": [],
            "shapes": [{"type": "skeleton", "frame": f, "occluded": False, "outside": False, "z_order": 0,
                        "rotation": 0.0, "points": [], "attributes": []} for f in sorted(keyframes)],
            "elements": elements}


def _points_at(track: dict, frame: int) -> dict[str, list[float]]:
    return {_IDS[e["label_id"]]: s["points"] for e in track["elements"] for s in e["shapes"]
            if s["frame"] == frame and not s["outside"]}


class TestDraftCourtTrack:
    def test_four_placed_points_become_a_full_draft_and_keep_the_users_points(self) -> None:
        truth = _truth()
        mine = {k: truth[k] for k in _CORNERS}
        original = _track({3: mine})
        before = copy.deepcopy(original)

        drafted, report = draft_court_track(original, _IDS, width=_W, height=_H)

        assert original == before  # pure
        assert drafted["id"] == original["id"]
        points = _points_at(drafted, 3)
        assert set(points) == set(truth)
        assert all(points[k] == list(mine[k]) for k in _CORNERS)
        assert (report[0].frame, report[0].placed, report[0].added) == (3, 4, len(truth) - 4)

    def test_every_keyframe_with_four_points_is_drafted_on_its_own(self) -> None:
        truth = _truth()
        mine = {k: truth[k] for k in _CORNERS}
        drafted, report = draft_court_track(_track({2: mine, 9: mine}), _IDS, width=_W, height=_H)
        assert [r.frame for r in report] == [2, 9] and all(r.added == len(truth) - 4 for r in report)
        assert set(_points_at(drafted, 2)) == set(_points_at(drafted, 9)) == set(truth)

    def test_a_keyframe_with_too_few_points_is_left_alone_and_reported(self) -> None:
        truth = _truth()
        original = _track({4: {k: truth[k] for k in _CORNERS[:3]}})
        drafted, report = draft_court_track(original, _IDS, width=_W, height=_H)
        assert drafted == original
        assert report[0].added == 0 and report[0].skipped

    def test_nodes_left_outside_are_filled_and_drafting_twice_changes_nothing_more(self) -> None:
        truth = _truth()
        keyframe = {**{k: truth[k] for k in _CORNERS}, "m_c": None}  # "not visible", but inside the image
        drafted, _ = draft_court_track(_track({1: keyframe}), _IDS, width=_W, height=_H)
        assert "m_c" in _points_at(drafted, 1)
        again, report = draft_court_track(drafted, _IDS, width=_W, height=_H)
        assert again == drafted and report[0].added == 0

    def test_a_node_that_leaves_the_image_in_a_later_keyframe_is_closed_with_outside(self) -> None:
        """Regression: CVAT keeps a shape until another says `outside`, so it hung at its old place."""
        near, panned = _truth(), _truth(pan=300)
        keyframes = {3: {k: near[k] for k in (*_LEFT_HALF, "c_br")},  # c_br at u = 1220: inside
                     9: {k: panned[k] for k in _LEFT_HALF}}  # panned right, c_br -> u = 1520: outside
        drafted, report = draft_court_track(_track(keyframes), _IDS, width=_W, height=_H)

        c_br = next(e for e in drafted["elements"] if _IDS[e["label_id"]] == "c_br")
        assert [(s["frame"], s["outside"]) for s in c_br["shapes"]] == [(3, False), (9, True)]
        assert "c_br" not in _points_at(drafted, 9)
        assert report[-1].hidden >= 1
        again, second = draft_court_track(drafted, _IDS, width=_W, height=_H)
        assert again == drafted and second[-1].hidden == 0

    def test_landmarks_outside_the_image_stay_out(self) -> None:
        truth = _truth()
        drafted, _ = draft_court_track(_track({1: {k: truth[k] for k in _LEFT_HALF}}), _IDS,
                                       width=_NARROW, height=_H)
        assert set(_points_at(drafted, 1)) == {n for n, (u, v) in truth.items() if 0 <= u < _NARROW and 0 <= v < _H}
