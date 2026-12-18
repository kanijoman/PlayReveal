"""ByteTrack wiring with the real library: mid-confidence detections must keep one identity.

Regression for #96: ``tracker_iou_threshold`` was passed as ByteTrack's
``minimum_matching_threshold``, which is a maximum *cost* on ``1 - IoU * confidence``
(not a minimum IoU), so a still box below ~0.6 confidence never continued its track.
"""

from __future__ import annotations

import pytest

from playreveal.config import Phase1Config
from playreveal.detection.models import BoundingBox, Detection, DetectionBatch, DetectionClass
from playreveal.tracking.tracker import MultiObjectTracker, TrackerConfig

pytestmark = pytest.mark.unit

N_FRAMES = 12


def _still_player(confidence: float, frame_idx: int) -> DetectionBatch:
    detection = Detection(
        bbox=BoundingBox(x_min=100.0, y_min=200.0, x_max=160.0, y_max=320.0),
        detection_class=DetectionClass.PLAYER,
        confidence=confidence,
        frame_idx=frame_idx,
        timestamp_ms=frame_idx * 40.0,
    )
    return DetectionBatch(detections=[detection], frame_idx=frame_idx, timestamp_ms=frame_idx * 40.0)


class TestMidConfidenceKeepsIdentity:
    @pytest.mark.parametrize("confidence", [0.45, 0.50, 0.58, 0.62, 0.95])
    def test_still_box_keeps_a_single_track_id_regression(self, confidence: float) -> None:
        """Symptom: ids 1, -, 2, -, 3... (or none at all) for a motionless box at 0.45-0.62 confidence."""
        tracker = MultiObjectTracker(TrackerConfig())
        ids_per_frame = [
            [s.track_id for s in tracker.update(_still_player(confidence, i)).snapshots]
            for i in range(N_FRAMES)
        ]
        assert all(len(ids) == 1 for ids in ids_per_frame), ids_per_frame
        assert len({ids[0] for ids in ids_per_frame}) == 1, ids_per_frame

    def test_detection_at_the_detector_floor_starts_a_track(self) -> None:
        """The detector delivers from confidence_threshold; ByteTrack must not require 0.1 more."""
        floor = Phase1Config().confidence_threshold
        tracker = MultiObjectTracker(TrackerConfig())
        assert tracker.update(_still_player(floor, 0)).snapshots


class TestMatchingThresholdSemantics:
    def test_tracker_default_matches_pipeline_default(self) -> None:
        assert TrackerConfig().matching_threshold == Phase1Config().tracker_matching_threshold

    def test_default_is_a_cost_not_an_iou(self) -> None:
        """A cost threshold below 0.5 rejects any pair under 0.5 confidence: it must stay permissive."""
        assert Phase1Config().tracker_matching_threshold >= 0.7


class TestBallStaysOutOfTheTracker:
    def test_ball_detections_never_become_tracks_regression(self) -> None:
        """#97: ByteTrack made BALL tracks that the pipeline stored next to its own ball (id -1).

        Symptom: two BALL records per frame (the ByteTrack id plus -1). The ball is not a tracked
        object: the pipeline injects the best ball detection itself, so the tracker only emits people.
        """
        tracker = MultiObjectTracker(TrackerConfig())
        for i in range(N_FRAMES):
            player = _still_player(0.9, i).detections[0]
            ball = player.model_copy(update={
                "detection_class": DetectionClass.BALL,
                "bbox": BoundingBox(x_min=400.0, y_min=300.0, x_max=424.0, y_max=324.0),
            })
            batch = DetectionBatch(detections=[player, ball], frame_idx=i, timestamp_ms=i * 40.0)
            snapshots = tracker.update(batch).snapshots
            assert [s.detection_class for s in snapshots] == [DetectionClass.PLAYER]

    def test_batch_of_only_a_ball_still_advances_the_tracker(self) -> None:
        """A frame with only a ball is an empty frame for the tracker, not a skipped one."""
        tracker = MultiObjectTracker(TrackerConfig())
        tracker.update(_still_player(0.9, 0))
        ball = _still_player(0.9, 1).detections[0].model_copy(update={"detection_class": DetectionClass.BALL})
        batch = DetectionBatch(detections=[ball], frame_idx=1, timestamp_ms=40.0)
        assert tracker.update(batch).snapshots == []
