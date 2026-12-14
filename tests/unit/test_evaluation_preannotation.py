"""Unit tests for SAM output → bench boxes (playreveal/evaluation/preannotation.py)."""

from __future__ import annotations

import pytest

from playreveal.evaluation.annotations import TrackClass
from playreveal.evaluation.preannotation import SamFrame, sam_frames_to_boxes

pytestmark = pytest.mark.unit

_PROMPTS = {"basketball player": TrackClass.PLAYER, "basketball": TrackClass.BALL}


def _frame(idx: int, ids: list[int], boxes: list[tuple[float, float, float, float]],
           prompt_to_obj_ids: dict[str, list[int]] | None = None) -> SamFrame:
    return SamFrame(frame_idx=idx, object_ids=ids, boxes_xyxy=boxes,
                    prompt_to_obj_ids=prompt_to_obj_ids or {"basketball player": [1], "basketball": [2]})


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
