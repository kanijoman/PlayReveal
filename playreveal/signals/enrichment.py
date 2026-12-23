"""From what is seen in a frame to its records: court positions, movement and who is close to whom."""

from __future__ import annotations

from collections.abc import Iterable

from playreveal.court.coordinates import FrameCourt, VideoCourt
from playreveal.court.models import CourtPoint
from playreveal.export.models import EnrichedTrackRecord, ProximityRecord
from playreveal.signals.derivator import SignalDerivator
from playreveal.tracking.models import TrackFrame, TrackSnapshot


def enrich_video(
    frames: Iterable[TrackFrame], court: VideoCourt, derivator: SignalDerivator, max_pair_distance_m: float
) -> tuple[list[EnrichedTrackRecord], list[ProximityRecord]]:
    """The records and the pairs of all the frames of a video, given in order (see `enrich`)."""
    starts = {stretch.start for stretch in court.stretches}
    records: list[EnrichedTrackRecord] = []
    proximity: list[ProximityRecord] = []
    for frame in frames:
        if frame.frame_idx in starts:
            derivator.reset()  # across a cut nobody moves from where they were
        found, close = enrich(frame, court.frames.get(frame.frame_idx), derivator, max_pair_distance_m)
        records += found
        proximity += close
    return records, proximity


def enrich(
    frame: TrackFrame, court: FrameCourt | None, derivator: SignalDerivator, max_pair_distance_m: float
) -> tuple[list[EnrichedTrackRecord], list[ProximityRecord]]:
    """A record per person or ball of the frame, and the pairs of players closer than *max_pair_distance_m*.

    Without a court nobody has a position, nor what is derived from it.
    The frames of a video are given in order: *derivator* remembers where everyone was.
    """
    # One vectorised projection per frame, shared by the signals and the proximity pairs.
    positions = court.tracks_to_court(frame.snapshots) if court is not None else {}
    records = [_record(seen, positions.get(seen.track_id), derivator) for seen in frame.snapshots]
    pairs = derivator.proximity_pairs(frame, positions, max_pair_distance_m)
    return records, [ProximityRecord.from_pair(pair, frame.timestamp_ms) for pair in pairs]


def _record(seen: TrackSnapshot, position: CourtPoint | None, derivator: SignalDerivator) -> EnrichedTrackRecord:
    signal = derivator.update(seen.track_id, seen.frame_idx, position)
    return EnrichedTrackRecord(
        track_id=seen.track_id,
        frame_idx=seen.frame_idx,
        timestamp_ms=seen.timestamp_ms,
        bbox=seen.bbox,
        court_pos=position,
        confidence=seen.confidence,
        track_state=seen.state,
        detection_class=seen.detection_class,
        velocity_ms=signal.velocity_ms,
        acceleration_ms2=signal.acceleration_ms2,
        heading_deg=signal.heading_deg,
        is_stationary=signal.is_stationary,
        is_in_court=position is None or position.is_in_court(),
    )
