"""Unit tests for MultiObjectTracker (ByteTrack wrapper)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from playreveal.detection.models import BoundingBox, Detection, DetectionBatch, DetectionClass
from playreveal.tracking.models import TrackState
from playreveal.tracking.tracker import MultiObjectTracker, TrackerConfig

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_batch(
    detections: list[Detection] | None = None,
    frame_idx: int = 0,
) -> DetectionBatch:
    return DetectionBatch(
        detections=detections or [],
        frame_idx=frame_idx,
        timestamp_ms=float(frame_idx * 40),
    )


def _make_detection(
    x: float = 100.0,
    y: float = 200.0,
    w: float = 60.0,
    h: float = 120.0,
    cls: DetectionClass = DetectionClass.PLAYER,
    confidence: float = 0.85,
    frame_idx: int = 0,
) -> Detection:
    return Detection(
        bbox=BoundingBox(x_min=x, y_min=y, x_max=x + w, y_max=y + h),
        detection_class=cls,
        confidence=confidence,
        frame_idx=frame_idx,
        timestamp_ms=float(frame_idx * 40),
    )


def _make_sv_tracked(
    n: int = 1,
    start_id: int = 1,
) -> MagicMock:
    """Return a mock sv.Detections with n tracks."""
    import supervision as sv

    if n == 0:
        return sv.Detections.empty()

    xyxy = np.array([[100.0 + i * 150, 200.0, 160.0 + i * 150, 320.0] for i in range(n)], dtype=np.float32)
    confidence = np.array([0.85] * n, dtype=np.float32)
    class_id = np.array([0] * n, dtype=int)
    tracker_id = np.array([start_id + i for i in range(n)], dtype=int)

    det = sv.Detections(xyxy=xyxy, confidence=confidence, class_id=class_id)
    det.tracker_id = tracker_id
    return det


# ---------------------------------------------------------------------------
# Empty batch
# ---------------------------------------------------------------------------


class TestTrackerEmptyBatch:
    def test_update_empty_batch_returns_empty_snapshots(self) -> None:
        tracker = MultiObjectTracker()
        with patch.object(tracker._tracker, "update_with_detections", return_value=_make_sv_tracked(0)):
            frame = tracker.update(_make_batch([]))

        assert frame.snapshots == []
        assert frame.frame_idx == 0

    def test_update_empty_batch_preserves_frame_idx(self) -> None:
        tracker = MultiObjectTracker()
        with patch.object(tracker._tracker, "update_with_detections", return_value=_make_sv_tracked(0)):
            frame = tracker.update(_make_batch([], frame_idx=42))

        assert frame.frame_idx == 42
        assert frame.timestamp_ms == pytest.approx(42 * 40.0)


# ---------------------------------------------------------------------------
# Snapshot production
# ---------------------------------------------------------------------------


class TestTrackerSnapshotProduction:
    def test_update_with_detections_produces_snapshots(self) -> None:
        tracker = MultiObjectTracker()
        detections = [_make_detection(x=100.0 + i * 150) for i in range(3)]
        sv_result = _make_sv_tracked(n=3, start_id=1)

        with patch.object(tracker._tracker, "update_with_detections", return_value=sv_result):
            frame = tracker.update(_make_batch(detections))

        assert len(frame.snapshots) == 3

    def test_snapshot_has_correct_track_id(self) -> None:
        tracker = MultiObjectTracker()
        sv_result = _make_sv_tracked(n=1, start_id=7)

        with patch.object(tracker._tracker, "update_with_detections", return_value=sv_result):
            frame = tracker.update(_make_batch([_make_detection()]))

        assert frame.snapshots[0].track_id == 7

    def test_snapshot_bbox_matches_tracked_xyxy(self) -> None:
        tracker = MultiObjectTracker()
        sv_result = _make_sv_tracked(n=1, start_id=1)
        # xyxy for track 0: [100, 200, 160, 320]
        with patch.object(tracker._tracker, "update_with_detections", return_value=sv_result):
            frame = tracker.update(_make_batch([_make_detection()]))

        bbox = frame.snapshots[0].bbox
        assert bbox.x_min == pytest.approx(100.0)
        assert bbox.y_min == pytest.approx(200.0)
        assert bbox.x_max == pytest.approx(160.0)
        assert bbox.y_max == pytest.approx(320.0)


# ---------------------------------------------------------------------------
# State machine: TENTATIVE → CONFIRMED
# ---------------------------------------------------------------------------


class TestTrackerStateMachine:
    def test_state_is_tentative_before_min_hits(self) -> None:
        """With min_hits=3, a track seen only once must be TENTATIVE."""
        config = TrackerConfig(min_hits=3)
        tracker = MultiObjectTracker(config=config)
        sv_result = _make_sv_tracked(n=1, start_id=1)

        with patch.object(tracker._tracker, "update_with_detections", return_value=sv_result):
            frame = tracker.update(_make_batch([_make_detection()]))

        assert frame.snapshots[0].state == TrackState.TENTATIVE

    def test_state_becomes_confirmed_after_min_hits(self) -> None:
        """After min_hits consecutive updates, TENTATIVE → CONFIRMED."""
        config = TrackerConfig(min_hits=3)
        tracker = MultiObjectTracker(config=config)
        sv_result = _make_sv_tracked(n=1, start_id=1)

        for i in range(3):
            with patch.object(tracker._tracker, "update_with_detections", return_value=sv_result):
                frame = tracker.update(_make_batch([_make_detection(frame_idx=i)], frame_idx=i))

        assert frame.snapshots[0].state == TrackState.CONFIRMED


# ---------------------------------------------------------------------------
# Reset
# ---------------------------------------------------------------------------


class TestTrackerReset:
    def test_reset_clears_hit_counter(self) -> None:
        """After reset(), hits must restart — same track_id should be TENTATIVE again."""
        config = TrackerConfig(min_hits=3)
        tracker = MultiObjectTracker(config=config)
        sv_result = _make_sv_tracked(n=1, start_id=1)

        # Confirm track 1
        for i in range(3):
            with patch.object(tracker._tracker, "update_with_detections", return_value=sv_result):
                tracker.update(_make_batch([_make_detection(frame_idx=i)], frame_idx=i))

        tracker.reset()

        # Now same track_id should be TENTATIVE (hits cleared)
        with patch.object(tracker._tracker, "update_with_detections", return_value=sv_result):
            frame = tracker.update(_make_batch([_make_detection()]))

        assert frame.snapshots[0].state == TrackState.TENTATIVE

    def test_reset_clears_class_registry(self) -> None:
        """After reset(), the class registry must be empty."""
        tracker = MultiObjectTracker()
        sv_result = _make_sv_tracked(n=1, start_id=1)

        with patch.object(tracker._tracker, "update_with_detections", return_value=sv_result):
            tracker.update(_make_batch([_make_detection()]))

        assert len(tracker._class_registry) > 0
        tracker.reset()
        assert tracker._class_registry == {}


# ---------------------------------------------------------------------------
# Class registry consistency
# ---------------------------------------------------------------------------


class TestTrackerClassRegistry:
    def test_class_is_consistent_across_frames(self) -> None:
        """Once a track_id is registered as PLAYER, subsequent frames must keep PLAYER."""
        tracker = MultiObjectTracker()
        sv_result = _make_sv_tracked(n=1, start_id=5)

        # First update: registers track 5 → PLAYER
        with patch.object(tracker._tracker, "update_with_detections", return_value=sv_result):
            f1 = tracker.update(_make_batch([_make_detection(cls=DetectionClass.PLAYER)]))

        # Second update: same track_id but different class in the raw detection
        with patch.object(tracker._tracker, "update_with_detections", return_value=sv_result):
            f2 = tracker.update(_make_batch([_make_detection(cls=DetectionClass.REFEREE, frame_idx=1)], frame_idx=1))

        assert f1.snapshots[0].detection_class == DetectionClass.PLAYER
        assert f2.snapshots[0].detection_class == DetectionClass.PLAYER, (
            "Class must be preserved from registry across frames"
        )


# ---------------------------------------------------------------------------
# Frame rate (issue #23)
# ---------------------------------------------------------------------------


class TestTrackerFrameRateRegression:
    """Regression #23: sv.ByteTrack always received frame_rate=25.

    Symptom: ByteTrack scales lost_track_buffer by frame_rate / 30, so a stream
    processed at 5 or 50 fps kept lost tracks for the wrong wall-clock time.
    Fix: TrackerConfig carries the fps of the processed stream and the tracker
    passes it to sv.ByteTrack on creation and on reset().
    """

    @pytest.mark.parametrize("fps", [5.0, 12.5, 29.97, 50.0])
    def test_bytetrack_receives_configured_frame_rate(self, fps: float) -> None:
        with patch("playreveal.tracking.tracker.sv.ByteTrack") as byte_track:
            tracker = MultiObjectTracker(TrackerConfig(frame_rate=fps))
            tracker.reset()

        assert byte_track.call_count == 2
        for call in byte_track.call_args_list:
            assert call.kwargs["frame_rate"] == fps
