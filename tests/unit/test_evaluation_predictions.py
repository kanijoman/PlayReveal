"""Rules a candidate's predictions must satisfy before they are scored (playreveal/evaluation/predictions.py, #130)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from playreveal.evaluation.annotations import AnnotatedBox, AnnotatedEvent, TrackClass
from playreveal.evaluation.predictions import ClipPrediction, load_prediction, save_prediction

pytestmark = pytest.mark.unit

_IDENTITY = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def _box(frame: int, track_id: int, cls: TrackClass = TrackClass.PLAYER) -> AnnotatedBox:
    return AnnotatedBox(frame=frame, track_id=track_id, x=10 * track_id, y=20, w=30, h=60, cls=cls)


def test_a_consistent_prediction_is_accepted() -> None:
    prediction = ClipPrediction(
        clip_id="c1",
        boxes=[_box(1, 1), _box(1, 2, TrackClass.REFEREE), _box(1, 9, TrackClass.BALL), _box(2, 1)],
        homographies={1: _IDENTITY}, events=[AnnotatedEvent(frame=2, kind="shot")])
    assert len(prediction.boxes) == 4


class TestBoxes:
    def test_one_id_on_two_people_in_the_same_frame_is_rejected(self) -> None:
        """Regression: a single id 7 on two people for 10 frames scored HOTA 1.000 (TrackEval refuses it)."""
        boxes = [AnnotatedBox(frame=f, track_id=7, x=x, y=20, w=30, h=60, cls=TrackClass.PLAYER)
                 for f in range(1, 11) for x in (10, 200)]
        with pytest.raises(ValidationError, match=r"track 7 has two boxes in frame 1"):
            ClipPrediction(clip_id="c1", boxes=boxes)

    def test_a_track_that_changes_class_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match=r"track 3 changes class at frame 2"):
            ClipPrediction(clip_id="c1", boxes=[_box(1, 3), _box(2, 3, TrackClass.BALL)])


class TestHomographies:
    @pytest.mark.parametrize("matrix", [
        [[1.0, 0.0], [0.0, 1.0]],  # 2 x 2
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],  # 2 x 3
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0]],  # ragged
        [[1.0, 0.0, 0.0], [0.0, math.nan, 0.0], [0.0, 0.0, 1.0]],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, math.inf]],
    ])
    def test_a_matrix_that_is_not_a_finite_3x3_is_rejected(self, matrix: list[list[float]]) -> None:
        with pytest.raises(ValidationError, match="homograph"):
            ClipPrediction(clip_id="c1", homographies={3: matrix})


    @pytest.mark.parametrize("frame", [0, -1])
    def test_a_frame_before_the_first_is_rejected(self, frame: int) -> None:
        """Review of #142: frames count from 1; a matrix keyed 0 was never used and the clip still scored."""
        with pytest.raises(ValidationError, match="frames count from 1"):
            ClipPrediction(clip_id="c1", homographies={frame: _IDENTITY})


class TestFramesWithinTheClip:
    @pytest.mark.parametrize("fields", [
        {"boxes": [_box(999, 1)]},
        {"homographies": {999: _IDENTITY}},
        {"events": [AnnotatedEvent(frame=999, kind="shot")]},
    ])
    def test_a_frame_beyond_the_clip_is_rejected_on_load(self, tmp_path: Path, fields: dict[str, object]) -> None:
        """Regression: a box at frame 999 of a clip of 10 was accepted."""
        save_prediction(ClipPrediction(clip_id="c1", **fields), tmp_path)
        with pytest.raises(ValueError, match="frame 999"):
            load_prediction(tmp_path, clip_id="c1", n_frames=10)

    def test_without_the_clip_length_nothing_is_checked(self, tmp_path: Path) -> None:
        save_prediction(ClipPrediction(clip_id="c1", boxes=[_box(999, 1)]), tmp_path)
        assert load_prediction(tmp_path, clip_id="c1").boxes[0].frame == 999
