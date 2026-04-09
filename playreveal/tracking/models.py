"""Tracking domain models — immutable."""

from __future__ import annotations

import enum

from pydantic import BaseModel

from playreveal.detection.models import BoundingBox, DetectionClass


class TrackState(enum.StrEnum):
    TENTATIVE = "TENTATIVE"  # seen fewer than min_hits times
    CONFIRMED = "CONFIRMED"  # stable track
    LOST = "LOST"  # not updated recently but still alive


class TrackSnapshot(BaseModel):
    """The state of a single tracked object at one point in time."""

    model_config = {"frozen": True}

    track_id: int
    detection_class: DetectionClass
    state: TrackState
    bbox: BoundingBox
    confidence: float
    frame_idx: int
    timestamp_ms: float


class TrackFrame(BaseModel):
    """All track snapshots for a single video frame."""

    model_config = {"frozen": True}

    frame_idx: int
    timestamp_ms: float
    snapshots: list[TrackSnapshot]

    def players(self) -> list[TrackSnapshot]:
        return [s for s in self.snapshots if s.detection_class == DetectionClass.PLAYER]

    def ball(self) -> TrackSnapshot | None:
        balls = [s for s in self.snapshots if s.detection_class == DetectionClass.BALL]
        if not balls:
            return None
        return max(balls, key=lambda s: s.confidence)

    def confirmed_players(self) -> list[TrackSnapshot]:
        return [s for s in self.players() if s.state == TrackState.CONFIRMED]
