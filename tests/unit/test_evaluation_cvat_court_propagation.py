"""The court track a person corrects in CVAT, built from a propagated draft (#160).

Tracks are shaped as the CVAT API returns them (`Track.to_dict()`): a skeleton with one shape per
keyframe and an element per node, each with its own shapes.
"""

from __future__ import annotations

import copy

import pytest

from playreveal.evaluation.cvat_court import propagated_court_track

_SUBLABELS = {101: "c_bl", 102: "c_br", 103: "ln_l_bb", 104: "ft_l_b"}


def _shape(frame: int, point: tuple[float, float], *, outside: bool = False) -> dict:
    return {"type": "points", "frame": frame, "occluded": False, "outside": outside, "z_order": 0,
            "rotation": 0.0, "points": list(point), "attributes": []}


def _track() -> dict:
    """The track CVAT holds before: nodes at frames the annotator once placed (wrongly, here)."""
    return {"id": 7, "frame": 0, "label_id": 1, "group": 0, "source": "manual", "attributes": [],
            "shapes": [{**_shape(0, (0, 0)), "type": "skeleton", "points": []}],
            "elements": [{"id": 70 + i, "label_id": label, "frame": 0, "group": 0, "source": "manual",
                          "attributes": [], "shapes": [_shape(0, (9.0, 9.0)), _shape(10, (9.0, 9.0))]}
                         for i, label in enumerate((101, 103))]}


def _points(track: dict, name: str) -> dict[int, tuple[float, float, bool]]:
    label = next(k for k, v in _SUBLABELS.items() if v == name)
    element = next(e for e in track["elements"] if e["label_id"] == label)
    return {s["frame"]: (*s["points"], s["outside"]) for s in element["shapes"]}


def test_each_drafted_frame_becomes_a_keyframe_with_its_nodes_and_frames_count_from_zero() -> None:
    drafts = {1: {"c_bl": (10.0, 20.0), "ln_l_bb": (30.0, 40.0)}, 21: {"c_bl": (11.0, 21.0), "ln_l_bb": (31.0, 41.0)}}
    out = propagated_court_track(_track(), _SUBLABELS, drafts)
    assert _points(out, "c_bl") == {0: (10.0, 20.0, False), 20: (11.0, 21.0, False)}
    assert _points(out, "ln_l_bb") == {0: (30.0, 40.0, False), 20: (31.0, 41.0, False)}


def test_what_the_track_held_before_is_replaced_and_the_task_ids_are_kept() -> None:
    out = propagated_court_track(_track(), _SUBLABELS, {1: {"c_bl": (1.0, 2.0)}})
    assert (out["id"], [e["id"] for e in out["elements"] if "id" in e]) == (7, [70])
    assert 10 not in _points(out, "c_bl")


def test_a_landmark_the_track_did_not_have_gets_a_new_node_with_its_label() -> None:
    out = propagated_court_track(_track(), _SUBLABELS, {1: {"c_bl": (1.0, 2.0), "ft_l_b": (3.0, 4.0)}})
    assert _points(out, "ft_l_b") == {0: (3.0, 4.0, False)}


def test_a_node_that_leaves_the_image_is_closed_so_it_does_not_hang_in_the_air() -> None:
    drafts = {1: {"c_bl": (1.0, 2.0), "c_br": (5.0, 6.0)}, 11: {"c_bl": (1.5, 2.5)}}
    out = propagated_court_track(_track(), _SUBLABELS, drafts)
    assert _points(out, "c_br") == {0: (5.0, 6.0, False), 10: (5.0, 6.0, True)}


def test_the_nodes_are_closed_where_the_play_is_not_the_court_for_example_a_replay() -> None:
    drafts = {1: {"c_bl": (1.0, 2.0)}, 31: {"c_bl": (9.0, 9.0)}}
    out = propagated_court_track(_track(), _SUBLABELS, drafts, close_at=[11])
    assert _points(out, "c_bl") == {0: (1.0, 2.0, False), 10: (1.0, 2.0, True), 30: (9.0, 9.0, False)}


def test_a_closing_on_a_drafted_frame_does_not_hide_its_nodes() -> None:
    out = propagated_court_track(_track(), _SUBLABELS, {1: {"c_bl": (1.0, 2.0)}, 11: {"c_bl": (2.0, 3.0)}}, close_at=[11])
    assert _points(out, "c_bl")[10] == (2.0, 3.0, False)


def test_the_skeleton_starts_at_the_first_drafted_frame() -> None:
    out = propagated_court_track(_track(), _SUBLABELS, {5: {"c_bl": (1.0, 2.0)}})
    assert out["frame"] == 4 and out["shapes"][0]["frame"] == 4
    assert all(e["frame"] == 4 for e in out["elements"])


def test_no_drafts_leave_the_track_as_it_was() -> None:
    assert propagated_court_track(_track(), _SUBLABELS, {}) == _track()


def test_the_given_track_is_not_modified() -> None:
    track = _track()
    before = copy.deepcopy(track)
    propagated_court_track(track, _SUBLABELS, {1: {"c_bl": (1.0, 2.0)}})
    assert track == before


@pytest.mark.parametrize("landmark", ["not_a_landmark"])
def test_a_landmark_the_task_does_not_define_is_refused(landmark: str) -> None:
    with pytest.raises(ValueError, match=landmark):
        propagated_court_track(_track(), _SUBLABELS, {1: {landmark: (1.0, 2.0)}})
