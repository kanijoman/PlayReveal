"""What is left of the records once the ball is resolved and the short tracks and the people out of play go."""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from itertools import chain

from playreveal.config import Phase1Config, seconds_to_frames
from playreveal.export.models import EnrichedTrackRecord, ProximityRecord
from playreveal.tracking.ball_interpolation import interpolate_ball_positions
from playreveal.tracking.ball_state import resolve_ball_contact
from playreveal.tracking.play_filter import filter_in_play


def filter_short_tracks(
    records: list[EnrichedTrackRecord], min_track_frames: int, replays: Iterable[range] = ()
) -> list[EnrichedTrackRecord]:
    """Return *records* with tracks appearing fewer than *min_track_frames* times removed: in the live play and in the
    *replays*, each on its own, because the same number may go on from one to the other.

    Pure function — the input list is never mutated."""
    replayed = set(chain.from_iterable(replays))
    tracks = [(r.track_id, r.frame_idx in replayed) for r in records]
    counts = Counter(tracks)
    return [r for r, track in zip(records, tracks, strict=True) if counts[track] >= min_track_frames]


def clean_records(
    records: list[EnrichedTrackRecord], *, fps: float, cfg: Phase1Config, stretches: Sequence[range],
    replays: Iterable[range] = (),
) -> list[EnrichedTrackRecord]:
    """Fill ball gaps, and drop short tracks and people out of play.

    *stretches* are the frames in a row that see the court (`VideoCourt.stretches`). Ball in hand vs in
    flight and its way between two detections need court positions (#36), and mean nothing across a cut.
    """
    records = _resolve_ball(records, fps, cfg, stretches)
    records = filter_short_tracks(records, cfg.min_track_frames, replays)
    if cfg.drop_out_of_play:
        records = filter_in_play(records, fps=fps, config=cfg.play_filter)
    return records


def _resolve_ball(
    records: list[EnrichedTrackRecord], fps: float, cfg: Phase1Config, stretches: Sequence[range]
) -> list[EnrichedTrackRecord]:
    """The records with the ball resolved inside each stretch, in the same order, and the guesses at the end."""
    out, guesses = list(records), []
    starts, inside = [stretch.start for stretch in stretches], defaultdict(list)
    for i, record in enumerate(records):
        k = bisect_right(starts, record.frame_idx) - 1
        if k >= 0 and record.frame_idx in stretches[k]:
            inside[k].append(i)
    for indices in inside.values():
        resolved = interpolate_ball_positions(
            resolve_ball_contact([records[i] for i in indices], fps=fps, config=cfg.ball_contact),
            fps=fps, max_velocity_m_per_s=cfg.ball_interp_max_speed_ms,
            max_gap_frames=seconds_to_frames(cfg.ball_interp_max_gap_s, fps), motion=cfg.motion,
        )
        for i, record in zip(indices, resolved, strict=False):
            out[i] = record
        guesses += resolved[len(indices):]
    return out + guesses


def clean_proximity(pairs: list[ProximityRecord], records: list[EnrichedTrackRecord]) -> list[ProximityRecord]:
    """Proximity pairs whose two tracks both still have a record on that frame."""
    present = {(r.track_id, r.frame_idx) for r in records}
    return [p for p in pairs
            if (p.track_id_a, p.frame_idx) in present and (p.track_id_b, p.frame_idx) in present]
