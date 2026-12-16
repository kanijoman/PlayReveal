"""Unit tests for SAM output → bench boxes (playreveal/evaluation/preannotation.py)."""

from __future__ import annotations

import pytest

from playreveal.evaluation.annotations import AnnotatedBox, TrackClass
from playreveal.evaluation.preannotation import (
    SamFrame,
    drop_oversized,
    overlapping_chunks,
    sam_frames_to_boxes,
    stitch_chunks,
)

pytestmark = pytest.mark.unit

_PROMPTS = {"basketball player": TrackClass.PLAYER, "basketball": TrackClass.BALL}


def _frame(idx: int, ids: list[int], boxes: list[tuple[float, float, float, float]],
           prompt_to_obj_ids: dict[str, list[int]] | None = None) -> SamFrame:
    return SamFrame(frame_idx=idx, object_ids=ids, boxes_xyxy=boxes,
                    prompt_to_obj_ids=({"basketball player": [1], "basketball": [2]}
                                       if prompt_to_obj_ids is None else prompt_to_obj_ids))


def test_boxes_use_one_based_frames_xywh_and_the_prompt_class() -> None:
    boxes = sam_frames_to_boxes(
        [_frame(0, [1, 2], [(10, 20, 50, 110), (300, 40, 320, 60)])], _PROMPTS
    )
    player, ball = sorted(boxes, key=lambda b: b.track_id)
    assert (player.frame, player.track_id, player.cls) == (1, 1, TrackClass.PLAYER)
    assert (player.x, player.y, player.w, player.h) == (10, 20, 40, 90)
    assert ball.cls == TrackClass.BALL


def test_class_learnt_on_an_earlier_frame_is_kept() -> None:
    frames = [
        _frame(0, [1], [(10, 20, 50, 110)]),
        _frame(1, [1], [(12, 20, 52, 110)], prompt_to_obj_ids={}),
    ]
    boxes = sam_frames_to_boxes(frames, _PROMPTS)
    assert [b.frame for b in boxes] == [1, 2]
    assert {b.cls for b in boxes} == {TrackClass.PLAYER}


@pytest.mark.parametrize(
    "box",
    [(10, 20, 10, 110), (10, 20, 50, 20), (50, 20, 10, 110)],  # zero or negative size
)
def test_degenerate_boxes_are_dropped(box: tuple[float, float, float, float]) -> None:
    assert sam_frames_to_boxes([_frame(0, [1], [box])], _PROMPTS) == []


def test_objects_from_unknown_prompts_are_dropped() -> None:
    frame = _frame(0, [9], [(10, 20, 50, 110)], prompt_to_obj_ids={"crowd": [9]})
    assert sam_frames_to_boxes([frame], _PROMPTS) == []


@pytest.mark.parametrize(
    ("n_items", "size", "expected"),
    [
        (0, 3, []),
        (3, 3, [(0, [0, 1, 2])]),
        (7, 3, [(0, [0, 1, 2]), (2, [2, 3, 4]), (4, [4, 5, 6])]),
        (8, 3, [(0, [0, 1, 2]), (2, [2, 3, 4]), (4, [4, 5, 6]), (6, [6, 7])]),
    ],
)
def test_overlapping_chunks_share_one_item(n_items: int, size: int,
                                           expected: list[tuple[int, list[int]]]) -> None:
    """Consecutive chunks share their boundary frame, so object ids can be stitched there."""
    assert list(overlapping_chunks(iter(range(n_items)), size)) == expected


def test_overlapping_chunks_reject_sizes_below_two() -> None:
    with pytest.raises(ValueError, match="size"):
        list(overlapping_chunks(iter(range(5)), 1))


_P = "basketball player"
_B = "basketball"


def _chunk(start: int, frames: list[SamFrame]) -> tuple[int, list[SamFrame]]:
    return start, frames


def test_stitching_keeps_the_id_of_an_object_across_chunks_and_drops_the_repeated_frame() -> None:
    first = [_frame(0, [1], [(10, 20, 50, 110)], {_P: [1]}),
             _frame(1, [1], [(12, 20, 52, 110)], {_P: [1]})]
    # SAM restarts its ids in every session: the same player is local id 7 in the second chunk.
    second = [_frame(0, [7], [(12, 20, 52, 110)], {_P: [7]}),
              _frame(1, [7], [(14, 20, 54, 110)], {_P: [7]})]
    out = list(stitch_chunks([_chunk(0, first), _chunk(1, second)], iou_threshold=0.5))
    assert [f.frame_idx for f in out] == [0, 1, 2]
    assert len({f.object_ids[0] for f in out}) == 1
    assert out[2].prompt_to_obj_ids == {_P: out[0].object_ids}


def test_new_object_in_a_later_chunk_never_reuses_an_earlier_id() -> None:
    first = [_frame(0, [1], [(10, 20, 50, 110)], {_P: [1]}),
             _frame(1, [1], [(10, 20, 50, 110)], {_P: [1]})]
    second = [_frame(0, [1], [(10, 20, 50, 110)], {_P: [1]}),
              _frame(1, [1, 2], [(10, 20, 50, 110), (400, 20, 440, 110)], {_P: [1, 2]})]
    out = list(stitch_chunks([_chunk(0, first), _chunk(1, second)], iou_threshold=0.5))
    old_id = out[0].object_ids[0]
    assert out[2].object_ids[0] == old_id
    assert out[2].object_ids[1] != old_id


@pytest.mark.parametrize(
    ("prev", "nxt", "same"),
    [
        (((10, 20, 50, 110), _P), ((10, 20, 50, 110), _B), False),  # same place, other prompt
        (((10, 20, 50, 110), _P), ((45, 20, 85, 110), _P), False),  # IoU below the threshold
        (((10, 20, 50, 110), _P), ((11, 20, 51, 110), _P), True),
    ],
)
def test_stitching_matches_only_same_prompt_and_enough_overlap(prev, nxt, same: bool) -> None:
    first = [_frame(0, [1], [prev[0]], {prev[1]: [1]})]
    second = [_frame(0, [3], [nxt[0]], {nxt[1]: [3]}), _frame(1, [3], [nxt[0]], {nxt[1]: [3]})]
    out = list(stitch_chunks([_chunk(0, first), _chunk(0, second)], iou_threshold=0.5))
    assert (out[0].object_ids == out[1].object_ids) is same


def test_stitching_without_chunks_yields_nothing() -> None:
    assert list(stitch_chunks([], iou_threshold=0.5)) == []


def _box(track_id: int, cls: TrackClass, side: float) -> AnnotatedBox:
    return AnnotatedBox(frame=1, track_id=track_id, x=0, y=0, w=side, h=side / 2, cls=cls)


def test_oversized_boxes_of_a_capped_class_are_dropped() -> None:
    """The "basketball" prompt also finds the court itself (half-frame boxes): not a ball."""
    boxes = [_box(1, TrackClass.BALL, 30), _box(2, TrackClass.BALL, 500), _box(3, TrackClass.PLAYER, 500)]
    kept = drop_oversized(boxes, {TrackClass.BALL: 0.1}, frame_height=1080)
    assert [b.track_id for b in kept] == [1, 3]


def test_drop_oversized_without_caps_keeps_everything() -> None:
    boxes = [_box(1, TrackClass.BALL, 500)]
    assert drop_oversized(boxes, {}, frame_height=1080) == boxes


class TestStitchThresholdBeforeAssignmentRegression:
    """The assignment maximised the IoU sum over all pairs and only then dropped those
    under the threshold: two sub-threshold pairs (0.49 + 0.49) beat one valid pair (0.6)
    and the object got a new id. Fix: sub-threshold weights are zeroed first."""

    def test_the_valid_match_wins(self) -> None:
        prev = [_frame(0, [1, 2], [(40, 0, 140, 100), (106, 0, 185.4, 100)], {_P: [1, 2]})]
        nxt = [_frame(0, [5, 6], [(65, 0, 165, 100), (6, 0, 106, 100)], {_P: [5, 6]}),
               _frame(1, [5, 6], [(65, 0, 165, 100), (6, 0, 106, 100)], {_P: [5, 6]})]
        out = list(stitch_chunks([_chunk(0, prev), _chunk(0, nxt)], iou_threshold=0.5))
        assert out[1].object_ids[0] == out[0].object_ids[0]  # local 5 continues global 1


class TestLateRedetectionKeepsTheIdRegression:
    """Symptom (#68): the new SAM session did not have an object on its first frame and
    found it a few frames later, so it got a brand-new id (6 new tracks at one boundary).
    Fix: within the grace window, a new local id claims an unclaimed object of the boundary."""

    _BOX = (10.0, 20.0, 50.0, 110.0)

    def _run(self, grace: int, appears_at: int = 3) -> list[SamFrame]:
        first = [_frame(0, [1], [self._BOX], {_P: [1]})]
        second = [_frame(0, [], [], {})] + [
            _frame(i, [9] if i >= appears_at else [], [self._BOX] if i >= appears_at else [],
                   {_P: [9]} if i >= appears_at else {})
            for i in range(1, 6)
        ]
        return list(stitch_chunks([_chunk(0, first), _chunk(0, second)],
                                  iou_threshold=0.5, grace_frames=grace))

    def test_object_found_inside_the_grace_window_keeps_its_id(self) -> None:
        out = self._run(grace=5)
        assert out[-1].object_ids == out[0].object_ids

    def test_object_found_after_the_grace_window_gets_a_new_id(self) -> None:
        out = self._run(grace=2)
        assert out[-1].object_ids != out[0].object_ids

    def test_two_late_objects_do_not_claim_the_same_boundary_object(self) -> None:
        first = [_frame(0, [1], [self._BOX], {_P: [1]})]
        second = [_frame(0, [], [], {}),
                  _frame(1, [8, 9], [self._BOX, (12.0, 20.0, 52.0, 110.0)], {_P: [8, 9]})]
        out = list(stitch_chunks([_chunk(0, first), _chunk(0, second)],
                                 iou_threshold=0.5, grace_frames=5))
        assert len(set(out[-1].object_ids)) == 2

    def test_an_object_claimed_by_an_earlier_late_object_is_not_claimed_again(self) -> None:
        first = [_frame(0, [1], [self._BOX], {_P: [1]})]
        second = [_frame(0, [], [], {}),
                  _frame(1, [8], [self._BOX], {_P: [8]}),
                  _frame(2, [8, 9], [self._BOX, self._BOX], {_P: [8, 9]})]
        out = list(stitch_chunks([_chunk(0, first), _chunk(0, second)],
                                 iou_threshold=0.5, grace_frames=5))
        assert out[1].object_ids[0] == out[0].object_ids[0]
        assert out[-1].object_ids[1] != out[0].object_ids[0]

    def test_default_has_no_grace_window(self) -> None:
        first = [_frame(0, [1], [self._BOX], {_P: [1]})]
        second = [_frame(0, [], [], {}), _frame(1, [9], [self._BOX], {_P: [9]})]
        out = list(stitch_chunks([_chunk(0, first), _chunk(0, second)], iou_threshold=0.5))
        assert out[-1].object_ids != out[0].object_ids


_R = "referee"
_PERSONS = {"basketball player": TrackClass.PLAYER, "referee": TrackClass.REFEREE, "basketball": TrackClass.BALL}


class TestClassIsDecidedPerTrackRegression:
    """A person never changes role: a different prompt on some frames is a SAM mistake. The
    class used to be the one of the first frame that saw the object (#87); now the track takes
    the class of the prompt that found it on most of its frames."""

    _BOX = (10.0, 20.0, 50.0, 110.0)

    def _frames(self, prompts: list[str]) -> list[SamFrame]:
        return [_frame(i, [7], [self._BOX], {p: [7]}) for i, p in enumerate(prompts)]

    def test_the_majority_prompt_decides_the_class_of_every_frame(self) -> None:
        boxes = sam_frames_to_boxes(self._frames([_R, _P, _P, _P]), _PERSONS)
        assert [b.cls for b in boxes] == [TrackClass.PLAYER] * 4

    def test_a_tie_keeps_the_class_seen_first(self) -> None:
        boxes = sam_frames_to_boxes(self._frames([_R, _R, _P, _P]), _PERSONS)
        assert {b.cls for b in boxes} == {TrackClass.REFEREE}

    def test_frames_before_the_first_prompt_hit_belong_to_the_track_too(self) -> None:
        frames = [_frame(0, [7], [self._BOX], {}), *self._frames([_P])[:1]]
        frames[1] = _frame(1, [7], [self._BOX], {_P: [7]})
        assert [b.frame for b in sam_frames_to_boxes(frames, _PERSONS)] == [1, 2]

    def test_person_prompts_stitch_across_chunks_by_geometry(self) -> None:
        first = [_frame(0, [1], [self._BOX], {_P: [1]})]
        second = [_frame(0, [4], [self._BOX], {_R: [4]}), _frame(1, [4], [self._BOX], {_R: [4]})]
        out = list(stitch_chunks([_chunk(0, first), _chunk(0, second)], iou_threshold=0.5,
                                 person_prompts=frozenset({_P, _R})))
        assert out[1].object_ids == out[0].object_ids

    def test_without_person_prompts_the_prompt_must_match(self) -> None:
        first = [_frame(0, [1], [self._BOX], {_P: [1]})]
        second = [_frame(0, [4], [self._BOX], {_R: [4]}), _frame(1, [4], [self._BOX], {_R: [4]})]
        out = list(stitch_chunks([_chunk(0, first), _chunk(0, second)], iou_threshold=0.5))
        assert out[1].object_ids != out[0].object_ids

    def test_a_person_never_stitches_with_the_ball(self) -> None:
        first = [_frame(0, [1], [self._BOX], {_P: [1]})]
        second = [_frame(0, [4], [self._BOX], {_B: [4]}), _frame(1, [4], [self._BOX], {_B: [4]})]
        out = list(stitch_chunks([_chunk(0, first), _chunk(0, second)], iou_threshold=0.5,
                                 person_prompts=frozenset({_P, _R})))
        assert out[1].object_ids != out[0].object_ids
