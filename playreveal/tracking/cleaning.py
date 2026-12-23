"""What is left of the records once the ball is resolved and the short tracks and the people out of play go."""

from __future__ import annotations

from collections import Counter

from playreveal.config import Phase1Config, seconds_to_frames
from playreveal.export.models import EnrichedTrackRecord, ProximityRecord
from playreveal.tracking.ball_interpolation import interpolate_ball_positions
from playreveal.tracking.ball_state import resolve_ball_contact
from playreveal.tracking.play_filter import filter_in_play


def filter_short_tracks(records: list[EnrichedTrackRecord], min_track_frames: int) -> list[EnrichedTrackRecord]:
    """Return *records* with tracks appearing fewer than *min_track_frames* times removed.

    Pure function — the input list is never mutated."""
    counts = Counter(r.track_id for r in records)
    return [r for r in records if counts[r.track_id] >= min_track_frames]


def clean_records(
    records: list[EnrichedTrackRecord], *, fps: float, cfg: Phase1Config, calibrated: bool
) -> list[EnrichedTrackRecord]:
    """Fill ball gaps, drop short tracks and, with a calibration, people out of play."""
    if calibrated:  # ball in hand vs in flight, and the speed between detections, need court positions (#36)
        records = resolve_ball_contact(records, fps=fps, config=cfg.ball_contact,
                                       stationary_threshold_ms=cfg.stationary_threshold_ms)
        records = interpolate_ball_positions(
            records, fps=fps, max_velocity_m_per_s=cfg.ball_interp_max_speed_ms,
            max_gap_frames=seconds_to_frames(cfg.ball_interp_max_gap_s, fps),
        )
    records = filter_short_tracks(records, min_track_frames=cfg.min_track_frames)
    if calibrated and cfg.drop_out_of_play:
        records = filter_in_play(records, fps=fps, config=cfg.play_filter)
    return records


def clean_proximity(pairs: list[ProximityRecord], records: list[EnrichedTrackRecord]) -> list[ProximityRecord]:
    """Proximity pairs whose two tracks both still have a record on that frame."""
    present = {(r.track_id, r.frame_idx) for r in records}
    return [p for p in pairs
            if (p.track_id_a, p.frame_idx) in present and (p.track_id_b, p.frame_idx) in present]
