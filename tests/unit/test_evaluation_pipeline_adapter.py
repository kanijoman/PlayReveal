"""Unit tests for the pipeline → bench prediction adapter."""

from __future__ import annotations

import numpy as np
import pytest

from playreveal.detection.models import DetectionClass
from playreveal.evaluation.annotations import TrackClass
from playreveal.evaluation.bench import BenchClip, ClipKind
from playreveal.evaluation.pipeline_adapter import BALL_TRACK_ID, timeline_to_prediction
from playreveal.identification.models import Team
from tests.tables import ball, rec, timeline

pytestmark = pytest.mark.unit

_CLIP = BenchClip(id="c", game_id="g", file="c.mp4", sha256="0" * 64, fps=30.0, frames=30,
                  width=1280, height=720, kind=ClipKind.BROADCAST, source="s", rights="r")


def test_resampled_indices_map_to_one_based_source_frames() -> None:
    # 30 fps source processed at 10 fps: frame_idx 0, 1, 2 are source frames 1, 4, 7
    seen = timeline([rec(5, frame, box=(100, 200, 140, 290)) for frame in range(3)], fps=10.0, total_frames=10)
    prediction = timeline_to_prediction(seen, clip=_CLIP)
    assert [b.frame for b in prediction.boxes] == [1, 4, 7]
    box = prediction.boxes[0]
    assert (box.x, box.y, box.w, box.h) == (100, 200, 40, 90)
    assert box.cls == TrackClass.PLAYER and box.track_id == 5


def test_ball_records_keep_class_and_get_a_valid_track_id() -> None:
    (box,) = timeline_to_prediction(timeline([ball(3, (600, 300))], fps=30.0), clip=_CLIP).boxes
    assert box.cls == TrackClass.BALL and box.track_id == BALL_TRACK_ID


def test_what_each_person_is_and_the_team_of_the_players() -> None:
    seen = timeline([rec(1, 0, team=Team.B), rec(2, 0, detection_class=DetectionClass.REFEREE),
                     rec(3, 0, detection_class=DetectionClass.OTHER), rec(4, 0)], fps=30.0)
    prediction = timeline_to_prediction(seen, clip=_CLIP)
    assert [box.cls for box in prediction.boxes] == [
        TrackClass.PLAYER, TrackClass.REFEREE, TrackClass.OTHER_PERSON, TrackClass.PLAYER]
    assert prediction.teams == {1: "B"}


def test_what_was_not_detected_is_not_scored() -> None:
    """Neither a guess of where the ball was between two detections (#104) nor a box with nothing in it."""
    seen = timeline([rec(1, 0), ball(1, (600, 300), interpolated=True), rec(2, 2, box=(50, 50, 50, 90)),
                     rec(3, 3, box=(50, 90, 80, 90), detection_class=DetectionClass.REFEREE)], fps=30.0)
    assert [box.track_id for box in timeline_to_prediction(seen, clip=_CLIP).boxes] == [1]


def test_single_homography_is_given_to_every_processed_frame() -> None:
    prediction = timeline_to_prediction(timeline(fps=10.0, total_frames=10), clip=_CLIP, homography=np.eye(3))
    assert sorted(prediction.homographies) == [1 + 3 * i for i in range(10)]
    assert prediction.homographies[1] == np.eye(3).tolist()


def test_without_homography_there_are_none() -> None:
    assert timeline_to_prediction(timeline(fps=30.0), clip=_CLIP).homographies == {}
