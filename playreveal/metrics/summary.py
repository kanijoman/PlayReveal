"""What the report lists of an analysis: who was seen and who was close to whom, in the live play (#118).

A timeline has a record of each one in every frame: too many to send to a web page, let alone to draw.
"""

from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from playreveal.export.models import (
    EnrichedTrackRecord,
    GameTimeline,
    ProximityRecord,
    ProximityStretch,
    TimelineSummary,
    TrackSummary,
)
from playreveal.export.track_exporter import SUMMARY_FILE


def summarise(timeline: GameTimeline, max_gap_s: float) -> TimelineSummary:
    """The summary of a timeline. A pair apart for no longer than *max_gap_s* is still the same stretch."""
    replayed, records = timeline.replayed_frames(), defaultdict(list)
    for record in timeline.records:
        if record.frame_idx not in replayed:
            records[record.track_id].append(record)
    pairs = defaultdict(list)
    for pair in timeline.proximity_records:  # there are none in a replay, where nobody has a position
        pairs[pair.track_id_a, pair.track_id_b].append(pair)
    stretches = [_stretch(run) for seen in pairs.values() for run in _runs(seen, max_gap_s * timeline.fps)]
    return TimelineSummary(
        tracks=sorted(map(_track, records.values()), key=lambda track: (track.first_timestamp_ms, track.track_id)),
        proximity=sorted(stretches, key=lambda stretch: (stretch.start_ms, stretch.track_id_a, stretch.track_id_b)),
    )


def _track(records: list[EnrichedTrackRecord]) -> TrackSummary:
    speeds = [record.velocity_ms for record in records if record.velocity_ms is not None]
    return TrackSummary(
        track_id=records[0].track_id, detection_class=records[0].detection_class,
        first_timestamp_ms=min(record.timestamp_ms for record in records), frame_count=len(records),
        avg_velocity_ms=sum(speeds) / len(speeds) if speeds else None,
    )


def _runs(pairs: list[ProximityRecord], max_gap: float) -> list[list[ProximityRecord]]:
    """The records of a pair, in order, split where more than *max_gap* frames go by from one to the next."""
    runs = [pairs[:1]]
    for before, pair in zip(pairs, pairs[1:], strict=False):
        if pair.frame_idx - before.frame_idx > max_gap:
            runs.append([])
        runs[-1].append(pair)
    return runs


def _stretch(run: list[ProximityRecord]) -> ProximityStretch:
    return ProximityStretch(
        track_id_a=run[0].track_id_a, track_id_b=run[0].track_id_b, start_ms=run[0].timestamp_ms,
        end_ms=run[-1].timestamp_ms, min_distance_m=min(pair.distance_m for pair in run),
    )


def summary_of(path: Path, max_gap_s: float) -> TimelineSummary:
    """The summary written next to the timeline of that file. An analysis from before there was one gets it now, which
    takes reading all of it."""
    return _read(path, path.stat().st_mtime_ns, max_gap_s)


@lru_cache(maxsize=2)  # whoever looks at a report goes from a page to the next
def _read(path: Path, _written_ns: int, max_gap_s: float) -> TimelineSummary:
    kept = path.with_name(SUMMARY_FILE)
    if kept.is_file():
        return TimelineSummary.model_validate_json(kept.read_text(encoding="utf-8"))
    return summarise(GameTimeline.model_validate_json(path.read_text(encoding="utf-8")), max_gap_s)
