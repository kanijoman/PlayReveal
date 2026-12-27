"""The ball between two detections, marked as a guess (#104).

With whoever has it at both of them, or in a straight line on the floor from one to the other if it changes hands (#206).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from playreveal.config import MotionConfig
from playreveal.court.models import CourtPoint
from playreveal.detection.models import BoundingBox, DetectionClass
from playreveal.export.models import EnrichedTrackRecord
from playreveal.signals.motion import UNKNOWN, Motion
from playreveal.tracking.ball_state import in_the_hands_of, players_by_frame
from playreveal.tracking.models import TrackState

_GUESS_CONFIDENCE = 0.5


def interpolate_ball_positions(
    records: list[EnrichedTrackRecord],
    fps: float,
    max_velocity_m_per_s: float = 20.0,
    max_gap_frames: int = 60,
    motion: MotionConfig | None = None,
) -> list[EnrichedTrackRecord]:
    """Return *records* extended with synthetic BALL entries for frames between detections.

    For each consecutive pair of real BALL detections the gap is filled (marked ``interpolated``), provided:
      • the gap is ≤ *max_gap_frames*
      • the implied velocity is ≤ *max_velocity_m_per_s*
      • both ends have a court position: a ball in flight has none, there is no floor to roll on

    In the same hands at both ends, it is with that person in every frame between them. If not, it goes straight from one
    end to the other. Its box goes straight in both cases.

    The function is pure — it never mutates the input list.
    """
    balls = sorted((r for r in records if r.detection_class == DetectionClass.BALL and not r.interpolated),
                   key=lambda r: r.frame_idx)
    free = {r.frame_idx for r in records} - {r.frame_idx for r in records if r.detection_class == DetectionClass.BALL}
    players, cfg = players_by_frame(records), motion or MotionConfig()
    synthetic: list[EnrichedTrackRecord] = []
    for anchor, nxt in zip(balls, balls[1:], strict=False):
        start, end, gap = anchor.court_pos, nxt.court_pos, nxt.frame_idx - anchor.frame_idx
        if start is None or end is None or not 1 < gap <= max_gap_frames:
            continue
        speed = math.hypot(end.x_m - start.x_m, end.y_m - start.y_m) * fps / gap
        if speed <= max_velocity_m_per_s:
            holder = _in_the_same_hands(anchor, nxt, players)
            # What is left where the holder is not seen: over a few frames, the line measures a jump of their box (#194).
            how = _straight(start, end, speed, cfg) if holder is None else UNKNOWN
            guesses = [_between(anchor, nxt, (start, end), frame, how)
                       for frame in range(anchor.frame_idx + 1, nxt.frame_idx) if frame in free]
            synthetic += [_with_the_holder(guess, holder, players) for guess in guesses]
    return records + synthetic


def _in_the_same_hands(
    anchor: EnrichedTrackRecord, nxt: EnrichedTrackRecord, players: Mapping[int, Sequence[EnrichedTrackRecord]]
) -> int | None:
    """The track of whoever has the ball at both ends, where it is exactly where they stand (`in_the_hands_of`)."""
    before, after = ({p.track_id for p in players.get(ball.frame_idx, ()) if p.court_pos == ball.court_pos}
                     for ball in (anchor, nxt))
    return next(iter(before & after), None)


def _with_the_holder(
    guess: EnrichedTrackRecord, holder: int | None, players: Mapping[int, Sequence[EnrichedTrackRecord]]
) -> EnrichedTrackRecord:
    """The *guess* with its holder; as it is if there is none, or nobody knows where they are in that frame."""
    for someone in players.get(guess.frame_idx, ()):
        if someone.track_id == holder and someone.court_pos is not None:
            return in_the_hands_of(someone, guess)
    return guess


def _straight(start: CourtPoint, end: CourtPoint, speed: float, cfg: MotionConfig) -> Motion:
    """From one place to the other, always at the same *speed*."""
    heading = math.degrees(math.atan2(end.y_m - start.y_m, end.x_m - start.x_m))
    return Motion(speed, heading_deg=heading, is_stationary=speed < cfg.stationary_ms)


def _between(
    anchor: EnrichedTrackRecord, nxt: EnrichedTrackRecord, roll: tuple[CourtPoint, CourtPoint],
    frame_idx: int, how: Motion,
) -> EnrichedTrackRecord:
    """The ball at *frame_idx*, linearly between two detections: its box, its instant and its place, along the *roll*."""
    t = (frame_idx - anchor.frame_idx) / (nxt.frame_idx - anchor.frame_idx)

    def middle(first: Sequence[float], second: Sequence[float]) -> list[float]:
        return [a + (b - a) * t for a, b in zip(first, second, strict=True)]

    x_min, y_min, x_max, y_max = middle(_corners(anchor.bbox), _corners(nxt.bbox))
    x_m, y_m = middle(*((end.x_m, end.y_m) for end in roll))
    place = CourtPoint(x_m=x_m, y_m=y_m)
    return EnrichedTrackRecord(
        track_id=anchor.track_id,
        frame_idx=frame_idx,
        timestamp_ms=middle([anchor.timestamp_ms], [nxt.timestamp_ms])[0],
        bbox=BoundingBox(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max),
        court_pos=place,
        confidence=_GUESS_CONFIDENCE,
        track_state=TrackState.CONFIRMED,
        detection_class=DetectionClass.BALL,
        velocity_ms=how.velocity_ms,
        acceleration_ms2=how.acceleration_ms2,
        heading_deg=how.heading_deg,
        is_stationary=how.is_stationary,
        is_in_court=place.is_in_court(),
        interpolated=True,
    )


def _corners(box: BoundingBox) -> tuple[float, float, float, float]:
    return box.x_min, box.y_min, box.x_max, box.y_max
