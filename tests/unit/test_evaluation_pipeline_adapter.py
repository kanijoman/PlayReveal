"""Unit tests for the pipeline → bench prediction adapter."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pytest

from playreveal.court.models import CourtPoint
from playreveal.detection.models import BoundingBox, DetectionClass
from playreveal.evaluation.annotations import TrackClass
from playreveal.evaluation.bench import BenchClip, ClipKind
from playreveal.evaluation.pipeline_adapter import BALL_TRACK_ID, timeline_to_prediction
from playreveal.export.models import EnrichedTrackRecord, GameTimeline
from playreveal.tracking.models import TrackState

pytestmark = pytest.mark.unit


def _record(track_id: int, frame_idx: int, cls: DetectionClass = DetectionClass.PLAYER) -> EnrichedTrackRecord:
    return EnrichedTrackRecord(
        track_id=track_id, frame_idx=frame_idx, timestamp_ms=frame_idx * 100.0,
        bbox=BoundingBox(x_min=100, y_min=200, x_max=140, y_max=290),
        court_pos=CourtPoint(x_m=1.0, y_m=1.0), confidence=0.9,
        track_state=TrackState.CONFIRMED, detection_class=cls, velocity_ms=0.0,
        acceleration_ms2=0.0, heading_deg=0.0, is_stationary=False,
    )


def _timeline(fps: float, total: int, records: list[EnrichedTrackRecord]) -> GameTimeline:
    return GameTimeline(video_path="v.mp4", processed_at=datetime.now(UTC), fps=fps,
                        total_frames=total, records=records, proximity_records=[])


_CLIP = BenchClip(id="c", game_id="g", file="c.mp4", sha256="0" * 64, fps=30.0, frames=30,
                  width=1280, height=720, kind=ClipKind.BROADCAST, source="s", rights="r")


def test_resampled_indices_map_to_one_based_source_frames() -> None:
    # 30 fps source processed at 10 fps: frame_idx 0, 1, 2 are source frames 1, 4, 7
    timeline = _timeline(10.0, 10, [_record(5, 0), _record(5, 1), _record(5, 2)])
    prediction = timeline_to_prediction(timeline, clip=_CLIP)
    assert [b.frame for b in prediction.boxes] == [1, 4, 7]
    box = prediction.boxes[0]
    assert (box.x, box.y, box.w, box.h) == (100, 200, 40, 90)
    assert box.cls == TrackClass.PLAYER and box.track_id == 5


def test_ball_records_keep_class_and_get_a_valid_track_id() -> None:
    timeline = _timeline(30.0, 30, [_record(-1, 3, DetectionClass.BALL)])
    (box,) = timeline_to_prediction(timeline, clip=_CLIP).boxes
    assert box.cls == TrackClass.BALL and box.track_id == BALL_TRACK_ID


def test_single_homography_is_given_to_every_processed_frame() -> None:
    timeline = _timeline(10.0, 10, [])
    prediction = timeline_to_prediction(timeline, clip=_CLIP, homography=np.eye(3))
    assert sorted(prediction.homographies) == [1 + 3 * i for i in range(10)]
    assert prediction.homographies[1] == np.eye(3).tolist()


def test_without_homography_there_are_none() -> None:
    assert timeline_to_prediction(_timeline(30.0, 30, []), clip=_CLIP).homographies == {}
