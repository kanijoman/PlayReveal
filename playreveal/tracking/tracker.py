"""Multi-object tracker wrapping ByteTrack via the supervision library.

Single responsibility: maintain track identities across frames.
Delegates all tracking math to supervision.ByteTracker.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import supervision as sv

from playreveal.detection.models import BoundingBox, DetectionBatch, DetectionClass
from playreveal.tracking.models import TrackFrame, TrackSnapshot, TrackState


@dataclass(frozen=True)
class TrackerConfig:
    max_age: int = 60
    min_hits: int = 3
    # Maximum association cost 1 - IoU * confidence (ByteTrack's minimum_matching_threshold,
    # library default 0.8). It is a cost, not a minimum IoU: 0.4 would reject any pair
    # under 0.6 confidence even for a motionless box.
    matching_threshold: float = 0.8
    # Minimum confidence for a detection to open a new track.
    track_activation_threshold: float = 0.45
    # fps of the stream fed to update(); ByteTrack scales lost_track_buffer by it.
    frame_rate: float = 25.0


# ByteTrack opens tracks only from ``track_activation_threshold + 0.1`` (its det_thresh).
_BYTETRACK_NEW_TRACK_MARGIN = 0.1


class MultiObjectTracker:
    """Wraps supervision.ByteTracker and produces TrackFrame objects."""

    def __init__(self, config: TrackerConfig = TrackerConfig()) -> None:
        self._config = config
        self._tracker = self._new_byte_track()
        # Maps track_id → DetectionClass — preserved across frames for consistency.
        self._class_registry: dict[int, DetectionClass] = {}
        self._hits: dict[int, int] = {}

    def reset(self) -> None:
        """Reset tracker state. Call at the start of each new video."""
        self._tracker = self._new_byte_track()
        self._class_registry.clear()
        self._hits.clear()

    def _new_byte_track(self) -> sv.ByteTrack:
        return sv.ByteTrack(
            # Compensate the library's +0.1 so the configured value is the one that opens a track.
            track_activation_threshold=max(
                0.0, self._config.track_activation_threshold - _BYTETRACK_NEW_TRACK_MARGIN
            ),
            lost_track_buffer=self._config.max_age,
            minimum_matching_threshold=self._config.matching_threshold,
            frame_rate=self._config.frame_rate,
        )

    def update(self, batch: DetectionBatch) -> TrackFrame:
        """Feed a detection batch and get back a TrackFrame."""
        sv_detections = self._to_sv_detections(batch)
        tracked = self._tracker.update_with_detections(sv_detections)
        snapshots = self._to_snapshots(tracked, batch)
        return TrackFrame(
            frame_idx=batch.frame_idx,
            timestamp_ms=batch.timestamp_ms,
            snapshots=snapshots,
        )

    def _to_sv_detections(self, batch: DetectionBatch) -> sv.Detections:
        # The ball is not a tracked object (one instance, tiny, short hits): the pipeline
        # injects the best ball detection per frame itself, so it never enters ByteTrack.
        detections = [d for d in batch.detections if d.detection_class != DetectionClass.BALL]
        if not detections:
            return sv.Detections.empty()
        xyxy = np.array(
            [[d.bbox.x_min, d.bbox.y_min, d.bbox.x_max, d.bbox.y_max] for d in detections],
            dtype=np.float32,
        )
        confidence = np.array([d.confidence for d in detections], dtype=np.float32)
        class_id = np.array(
            [list(DetectionClass).index(d.detection_class) for d in detections],
            dtype=int,
        )
        return sv.Detections(xyxy=xyxy, confidence=confidence, class_id=class_id)

    def _to_snapshots(self, tracked: sv.Detections, batch: DetectionBatch) -> list[TrackSnapshot]:
        if tracked.tracker_id is None or len(tracked) == 0:
            return []
        snapshots: list[TrackSnapshot] = []
        for i, track_id in enumerate(tracked.tracker_id):
            tid = int(track_id)
            self._hits[tid] = self._hits.get(tid, 0) + 1
            cls = self._resolve_class(tracked, i, tid)
            state = self._resolve_state(tid)
            x1, y1, x2, y2 = tracked.xyxy[i]
            conf = float(tracked.confidence[i]) if tracked.confidence is not None else 0.5
            snapshots.append(
                TrackSnapshot(
                    track_id=tid,
                    detection_class=cls,
                    state=state,
                    bbox=BoundingBox(
                        x_min=float(x1), y_min=float(y1), x_max=float(x2), y_max=float(y2)
                    ),
                    confidence=conf,
                    frame_idx=batch.frame_idx,
                    timestamp_ms=batch.timestamp_ms,
                )
            )
        return snapshots

    def _resolve_class(self, tracked: sv.Detections, idx: int, track_id: int) -> DetectionClass:
        if track_id not in self._class_registry:
            class_id = int(tracked.class_id[idx]) if tracked.class_id is not None else 0
            classes = list(DetectionClass)
            cls = classes[class_id] if class_id < len(classes) else DetectionClass.PLAYER
            self._class_registry[track_id] = cls
        return self._class_registry[track_id]

    def _resolve_state(self, track_id: int) -> TrackState:
        hits = self._hits.get(track_id, 0)
        if hits < self._config.min_hits:
            return TrackState.TENTATIVE
        return TrackState.CONFIRMED
