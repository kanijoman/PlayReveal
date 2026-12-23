"""The ball between two detections: a straight line on the floor when it can be one, marked as a guess (#104)."""

from __future__ import annotations

import math
from collections.abc import Sequence

from playreveal.court.models import CourtPoint
from playreveal.detection.models import BoundingBox, DetectionClass
from playreveal.export.models import EnrichedTrackRecord
from playreveal.tracking.models import TrackState

_GUESS_CONFIDENCE = 0.5


def interpolate_ball_positions(
    records: list[EnrichedTrackRecord],
    fps: float,
    max_velocity_m_per_s: float = 20.0,
    max_gap_frames: int = 60,
) -> list[EnrichedTrackRecord]:
    """Return *records* extended with synthetic BALL entries for frames between detections.

    For each consecutive pair of real BALL detections the gap is filled with
    linearly-interpolated court positions and boxes (marked ``interpolated``), provided:
      • the gap is ≤ *max_gap_frames*
      • the implied velocity is ≤ *max_velocity_m_per_s*
      • neither end is a ball in flight

    Court positions only mean something with a calibration: callers skip uncalibrated videos.
    The function is pure — it never mutates the input list.
    """
    balls = sorted((r for r in records if r.detection_class == DetectionClass.BALL and not r.interpolated),
                   key=lambda r: r.frame_idx)
    free = {r.frame_idx for r in records} - {r.frame_idx for r in records if r.detection_class == DetectionClass.BALL}
    synthetic: list[EnrichedTrackRecord] = []
    for anchor, nxt in zip(balls, balls[1:], strict=False):
        speed = _rolling_speed(anchor, nxt, fps)
        if nxt.frame_idx - anchor.frame_idx > max_gap_frames or speed is None or speed > max_velocity_m_per_s:
            continue
        synthetic += [_between(anchor, nxt, frame, fps, speed)
                      for frame in range(anchor.frame_idx + 1, nxt.frame_idx) if frame in free]
    return records + synthetic


def _rolling_speed(anchor: EnrichedTrackRecord, nxt: EnrichedTrackRecord, fps: float) -> float | None:
    """Speed (m/s) from one detection to the next; None in the air, where there is no floor to roll on."""
    if anchor.ball_in_flight or nxt.ball_in_flight:
        return None
    apart = math.hypot(nxt.court_pos.x_m - anchor.court_pos.x_m, nxt.court_pos.y_m - anchor.court_pos.y_m)
    gap = nxt.frame_idx - anchor.frame_idx
    return apart * fps / gap if gap > 0 else 0.0


def _between(
    anchor: EnrichedTrackRecord, nxt: EnrichedTrackRecord, frame_idx: int, fps: float, speed: float
) -> EnrichedTrackRecord:
    """The ball at *frame_idx*, linearly between two detections (court position and box)."""
    t = (frame_idx - anchor.frame_idx) / (nxt.frame_idx - anchor.frame_idx)

    def middle(first: Sequence[float], second: Sequence[float]) -> list[float]:
        return [a + (b - a) * t for a, b in zip(first, second, strict=True)]

    x_min, y_min, x_max, y_max = middle(_corners(anchor.bbox), _corners(nxt.bbox))
    x_m, y_m = middle((anchor.court_pos.x_m, anchor.court_pos.y_m), (nxt.court_pos.x_m, nxt.court_pos.y_m))
    return EnrichedTrackRecord(
        track_id=anchor.track_id,
        frame_idx=frame_idx,
        timestamp_ms=frame_idx * (1000.0 / fps),
        bbox=BoundingBox(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max),
        court_pos=CourtPoint(x_m=x_m, y_m=y_m),
        confidence=_GUESS_CONFIDENCE,
        track_state=TrackState.CONFIRMED,
        detection_class=DetectionClass.BALL,
        velocity_ms=speed,
        acceleration_ms2=0.0,
        heading_deg=0.0,
        is_stationary=False,
        is_in_court=True,
        interpolated=True,
    )


def _corners(box: BoundingBox) -> tuple[float, float, float, float]:
    return box.x_min, box.y_min, box.x_max, box.y_max
