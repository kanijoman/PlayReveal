"""From what is seen in the frames to their records: court positions, movement and who is close to whom."""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict, deque
from collections.abc import Iterable, Sequence

import numpy as np

from playreveal.config import MotionConfig, Phase1Config
from playreveal.court.coordinates import VideoCourt
from playreveal.court.models import CourtPoint
from playreveal.export.models import EnrichedTrackRecord, ProximityRecord
from playreveal.signals.motion import UNKNOWN, Motion, motion_of
from playreveal.signals.proximity import proximity_pairs
from playreveal.tracking.models import BALL_TRACK_ID, TrackFrame, TrackSnapshot

_Placed = tuple[TrackFrame, dict[int, CourtPoint]]  # a frame, and where those in it stand, by track


def enrich_video(
    frames: Iterable[TrackFrame], court: VideoCourt, *, fps: float, cfg: Phase1Config
) -> tuple[list[EnrichedTrackRecord], list[ProximityRecord]]:
    """A record per person or ball of each frame, given in order, and the pairs of players close to each other.

    Without a court nobody has a position, nor what is derived from it.
    """
    seen: deque[_Placed] = deque()
    proximity: list[ProximityRecord] = []
    for frame in frames:
        here = court.frames.get(frame.frame_idx)
        # One vectorised projection per frame, for the movement and for the pairs.
        positions = here.tracks_to_court(frame.snapshots) if here is not None else {}
        proximity += proximity_pairs(frame, positions, cfg.proximity_max_distance_m)
        seen.append((frame, positions))
    motions = _motions(seen, court.stretches, fps, cfg.motion)
    records: list[EnrichedTrackRecord] = []
    while seen:  # each let go as it becomes records: those of a match take gigabytes
        frame, positions = seen.popleft()
        records += [_record(someone, positions.get(someone.track_id),
                            motions.pop((someone.track_id, someone.frame_idx), UNKNOWN)) for someone in frame.snapshots]
    return records, proximity


def _motions(
    seen: Iterable[_Placed], stretches: Sequence[range], fps: float, cfg: MotionConfig
) -> dict[tuple[int, int], Motion]:
    """How everyone with a place moves, by track and frame. Across a cut nobody goes from where they were.

    Not the ball: in the air its projection on the floor says nothing, and in someone's hands it moves like them (#36).
    """
    starts = [stretch.start for stretch in stretches]
    walks: dict[tuple[int, int], list[tuple[int, float, float]]] = defaultdict(list)
    for frame, positions in seen:
        shot = bisect_right(starts, frame.frame_idx)
        for track_id, place in positions.items():
            if track_id != BALL_TRACK_ID:
                walks[track_id, shot].append((frame.frame_idx, place.x_m, place.y_m))
    found: dict[tuple[int, int], Motion] = {}
    for (track_id, _), walk in walks.items():
        steps = np.array(walk)
        for (frame_idx, _, _), motion in zip(walk, motion_of(steps[:, 0], steps[:, 1:], fps, cfg), strict=True):
            found[track_id, frame_idx] = motion
    return found


def _record(seen: TrackSnapshot, position: CourtPoint | None, motion: Motion) -> EnrichedTrackRecord:
    return EnrichedTrackRecord(
        track_id=seen.track_id,
        frame_idx=seen.frame_idx,
        timestamp_ms=seen.timestamp_ms,
        bbox=seen.bbox,
        court_pos=position,
        confidence=seen.confidence,
        track_state=seen.state,
        detection_class=seen.detection_class,
        velocity_ms=motion.velocity_ms,
        acceleration_ms2=motion.acceleration_ms2,
        heading_deg=motion.heading_deg,
        is_stationary=motion.is_stationary,
        is_in_court=position is None or position.is_in_court(),
    )
