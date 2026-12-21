"""Export domain models — the canonical output of Phase 1."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel

from playreveal.court.models import CourtPoint
from playreveal.detection.models import BoundingBox, DetectionClass
from playreveal.signals.derivator import ProximityPair
from playreveal.tracking.models import TrackState


class PlayerTrackRecord(BaseModel):
    model_config = {"frozen": True}

    track_id: int
    frame_idx: int
    timestamp_ms: float
    bbox: BoundingBox
    court_pos: CourtPoint
    confidence: float
    track_state: TrackState
    detection_class: DetectionClass


class EnrichedTrackRecord(BaseModel):
    """PlayerTrackRecord extended with kinetic signals."""

    model_config = {"frozen": True}

    track_id: int
    frame_idx: int
    timestamp_ms: float
    bbox: BoundingBox
    court_pos: CourtPoint
    confidence: float
    track_state: TrackState
    detection_class: DetectionClass
    # None = speed not measured (first record of a track or after an occlusion restart): `null`
    # in the JSON, an empty cell in the CSV. Consumers must skip it, not read it as 0 (#144).
    velocity_ms: float | None
    acceleration_ms2: float
    heading_deg: float | None
    is_stationary: bool | None
    # True when court_pos is within FIBA court bounds (or no homography available).
    # Out-of-court records are kept in the timeline for Ola 3 event detection.
    is_in_court: bool = True
    # Ball only: True when it is not in anyone's hands. Its court_pos is then NOT a position (the
    # floor homography does not hold in the air) and velocity/acceleration are 0 (#36).
    ball_in_flight: bool = False
    # Ball only: True for a position filled between two detections (a guess, not an observation).
    interpolated: bool = False


class ProximityRecord(BaseModel):
    model_config = {"frozen": True}

    track_id_a: int
    track_id_b: int
    frame_idx: int
    timestamp_ms: float
    distance_m: float

    @classmethod
    def from_pair(cls, pair: ProximityPair, timestamp_ms: float) -> ProximityRecord:
        return cls(
            track_id_a=pair.track_id_a,
            track_id_b=pair.track_id_b,
            frame_idx=pair.frame_idx,
            timestamp_ms=timestamp_ms,
            distance_m=pair.distance_m,
        )


class GameTimeline(BaseModel):
    """Top-level output artifact of Phase 1."""

    video_path: str
    processed_at: datetime
    fps: float
    total_frames: int
    records: list[EnrichedTrackRecord]
    proximity_records: list[ProximityRecord]

    def to_csv_rows(self) -> list[dict[str, object]]:
        """Flatten records to a list of dicts suitable for csv.DictWriter."""
        rows: list[dict[str, object]] = []
        for r in self.records:
            rows.append(
                {
                    "track_id": r.track_id,
                    "frame_idx": r.frame_idx,
                    "timestamp_ms": r.timestamp_ms,
                    "court_x_m": r.court_pos.x_m,
                    "court_y_m": r.court_pos.y_m,
                    "velocity_ms": r.velocity_ms,
                    "acceleration_ms2": r.acceleration_ms2,
                    "heading_deg": r.heading_deg,
                    "is_stationary": r.is_stationary,
                    "is_in_court": r.is_in_court,
                    "ball_in_flight": r.ball_in_flight,
                    "interpolated": r.interpolated,
                    "confidence": r.confidence,
                    "track_state": r.track_state.value,
                    "detection_class": r.detection_class.value,
                }
            )
        return rows
