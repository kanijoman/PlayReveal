"""Export domain models — the canonical output of Phase 1."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel

from playreveal.court.models import CourtPoint
from playreveal.detection.models import BoundingBox, DetectionClass
from playreveal.signals.derivator import ProximityPair
from playreveal.tracking.models import TrackState


class EnrichedTrackRecord(BaseModel):
    """Someone, or the ball, in one frame: where they are seen, where they stand and how they move."""

    model_config = {"frozen": True}

    track_id: int
    frame_idx: int
    timestamp_ms: float
    bbox: BoundingBox
    # None = not known, here and in the speed below: `null` in the JSON, empty cells in the CSV.
    # Consumers must skip it, never read it as 0 (#20, #144). Position: the frame has no calibration, or
    # the ball is in the air. Speed: that, the first record of a track, or after an occlusion or a cut.
    court_pos: CourtPoint | None
    confidence: float
    track_state: TrackState
    detection_class: DetectionClass
    velocity_ms: float | None
    acceleration_ms2: float
    heading_deg: float | None
    is_stationary: bool | None
    # True when court_pos is within FIBA court bounds, or not known.
    # Out-of-court records are kept in the timeline for Ola 3 event detection.
    is_in_court: bool = True
    # Ball only: True when it is not in anyone's hands. It has no position then: what the camera
    # sees of the floor behind it says nothing of where it is (#36).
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
                    "court_x_m": r.court_pos.x_m if r.court_pos else None,
                    "court_y_m": r.court_pos.y_m if r.court_pos else None,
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
